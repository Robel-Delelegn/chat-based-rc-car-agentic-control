import crypto from 'node:crypto';
import express from 'express';
import dotenv from 'dotenv';
import { z } from 'zod';
import { tool } from '@langchain/core/tools';
import { ChatOpenAI } from '@langchain/openai';
import { createReactAgent } from '@langchain/langgraph/prebuilt';

dotenv.config();

const app = express();
const port = Number(process.env.PORT || 3000);
const modelName = process.env.OPENAI_MODEL || 'gpt-5';
const goalPublisherBase = (process.env.GOAL_PUBLISHER_URL || 'http://localhost:8080/goal').replace(/\/$/, '');
const goalServiceRoot = goalPublisherBase.replace(/\/goal$/, '');
const defaultWaitSeconds = 5;
const maxWaitSeconds = 120;
const maxIdleWaitSeconds = 600;
const goalPollIntervalMs = 1000;
const initialStatusRetryCount = 4;
const initialStatusRetryDelayMs = 250;
const maxGoalWaitMs = 20 * 60 * 1000;
const maxStatusErrorRetries = 5;
const terminalGoalStatuses = new Set(['succeeded', 'aborted', 'canceled', 'rejected', 'failed', 'timeout']);
const successfulGoalStatuses = new Set(['succeeded']);
const directedRotationChunkBiasRad = 0.01;

if (!process.env.OPENAI_API_KEY) {
  console.error('Missing OPENAI_API_KEY in environment.');
  process.exit(1);
}

const llm = new ChatOpenAI({ model: modelName });

const explicitPoseSchema = z.object({
  frame_id: z.string().nullable(),
  position: z.object({
    x: z.number(),
    y: z.number(),
    z: z.number().nullable(),
  }),
  orientation: z
    .object({
      x: z.number(),
      y: z.number(),
      z: z.number(),
      w: z.number(),
    })
    .nullable(),
});

const rotationStepSchema = z.object({
  theta: z.number(),
  unit: z.enum(['radians', 'degrees']),
});

const idleWaitStepSchema = z.object({
  seconds: z.number().positive().max(maxIdleWaitSeconds),
});

const plannerStepSchema = z.object({
  step: z.number().int().positive(),
  label: z.string(),
  kind: z.enum(['navigate_pose', 'move_relative', 'rotate_theta', 'wait_duration']),
  pose: explicitPoseSchema.nullable(),
  relative_move: z
    .object({
      direction: z.enum(['forward', 'backward', 'left', 'right']),
      meters: z.number().positive().max(10),
    })
    .nullable(),
  rotation: rotationStepSchema.nullable(),
  wait: idleWaitStepSchema.nullable(),
});

const missionPlanSchema = z.object({
  route: z.enum(['execute_plan', 'direct_agent', 'clarify']),
  response: z.string(),
  summary: z.string(),
  steps: z.array(plannerStepSchema).max(8),
});

const missionPlanner = llm.withStructuredOutput(missionPlanSchema, {
  name: 'robot_mission_plan',
});

app.use(express.json());
app.use(express.static('public'));

const sessions = new Map();
const houseSafeBounds = {
  minX: -6.2,
  maxX: 6.2,
  minY: -4.2,
  maxY: 4.2,
  interiorWidthM: 13.4,
  interiorDepthM: 9.4,
};
const knownDestinationsGuide =
  'Known map destinations (use explicit pose values): ' +
  'A(nav_mat_a)=-1.75,2.05,yaw=0.42; ' +
  'B(nav_mat_b)=3.35,0.55,yaw=-0.68; ' +
  'C(nav_mat_c)=-0.95,-2.55,yaw=1.08; ' +
  'D(nav_mat_d)=2.55,-1.85,yaw=2.34; ' +
  'E(nav_mat_e)=-3.20,-0.25,yaw=-1.31; ' +
  'F(nav_mat_f)=0.85,1.10,yaw=0.17.';
const orientationRule =
  'Quaternion rule for yaw-only goals: orientation x=0, y=0, z=sin(yaw/2), w=cos(yaw/2).';

function yawFromQuaternion(q = {}) {
  const x = Number(q.x ?? 0);
  const y = Number(q.y ?? 0);
  const z = Number(q.z ?? 0);
  const w = Number(q.w ?? 1);
  const sinyCosp = 2 * (w * z + x * y);
  const cosyCosp = 1 - 2 * (y * y + z * z);
  return Math.atan2(sinyCosp, cosyCosp);
}

function quaternionFromYaw(yaw) {
  return {
    x: 0,
    y: 0,
    z: Math.sin(yaw / 2),
    w: Math.cos(yaw / 2),
  };
}

function normalizeYaw(yaw) {
  let normalized = Number(yaw);
  if (!Number.isFinite(normalized)) return 0;
  while (normalized <= -Math.PI) normalized += Math.PI * 2;
  while (normalized > Math.PI) normalized -= Math.PI * 2;
  return normalized;
}

function degreesToRadians(degrees) {
  return (Number(degrees) * Math.PI) / 180;
}

function radiansToDegrees(radians) {
  return (Number(radians) * 180) / Math.PI;
}

function rotationToRadians(rotation) {
  const theta = Number(rotation?.theta);
  if (!Number.isFinite(theta)) {
    throw new Error('Rotation angle is invalid.');
  }

  const unit = String(rotation?.unit || 'radians').trim().toLowerCase();
  if (unit === 'degrees') {
    return degreesToRadians(theta);
  }
  if (unit === 'radians') {
    return theta;
  }

  throw new Error(`Unsupported rotation unit: ${unit}`);
}

function formatRotationSummary(thetaRadians) {
  const degrees = Math.abs(radiansToDegrees(thetaRadians));
  const direction = thetaRadians >= 0 ? 'left' : 'right';
  return `${degrees.toFixed(1)}deg ${direction}`;
}

// Keep each yaw change below pi so a requested 270-degree turn does not
// collapse into the shorter 90-degree rotation in the opposite direction.
function splitRotationRadians(thetaRadians) {
  if (!Number.isFinite(thetaRadians)) {
    throw new Error('Rotation angle is invalid.');
  }

  const epsilon = 1e-6;
  if (Math.abs(thetaRadians) <= epsilon) {
    return [];
  }

  const direction = thetaRadians >= 0 ? 1 : -1;
  let remaining = Math.abs(thetaRadians);
  const segments = [];
  const directedChunkLimit = Math.PI - directedRotationChunkBiasRad;

  while (remaining > Math.PI + epsilon) {
    segments.push(direction * directedChunkLimit);
    remaining -= directedChunkLimit;
  }

  if (remaining > epsilon) {
    segments.push(direction * remaining);
  }

  return segments;
}

function extractText(content) {
  if (typeof content === 'string') return content;
  if (!Array.isArray(content)) return '';
  return content.map((part) => part?.text || '').join('').trim();
}

function sleep(ms) {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function clampWaitSeconds(value, fallback = defaultWaitSeconds) {
  if (!Number.isFinite(value)) return fallback;
  return Math.max(1, Math.min(maxWaitSeconds, Math.ceil(value)));
}

function recommendedWaitSeconds(status) {
  if (status?.done) return 0;
  const eta = Number(status?.feedback?.estimated_time_remaining_sec);
  if (Number.isFinite(eta) && eta > 0) {
    return clampWaitSeconds(eta + 1);
  }
  return defaultWaitSeconds;
}

function clampIdleWaitSeconds(value) {
  if (!Number.isFinite(value)) {
    throw new Error('Wait duration is invalid.');
  }

  const seconds = Math.ceil(value);
  if (seconds < 1) {
    throw new Error('Wait duration must be at least 1 second.');
  }
  if (seconds > maxIdleWaitSeconds) {
    throw new Error(`Wait duration exceeds the maximum allowed ${maxIdleWaitSeconds} seconds.`);
  }
  return seconds;
}

function normalizeGoalStatus(status) {
  return String(status || '').trim().toLowerCase();
}

function isTerminalGoalStatus(status) {
  return terminalGoalStatuses.has(normalizeGoalStatus(status?.status)) || Boolean(status?.done);
}

function goalStatusSucceeded(status) {
  const normalized = normalizeGoalStatus(status?.status);
  if (successfulGoalStatuses.has(normalized)) return true;
  if (!status?.done) return false;
  return normalized === 'succeeded';
}

function sanitizePose(pose) {
  const position = pose?.position || {};
  const orientation = pose?.orientation || null;
  return {
    frame_id: pose?.frame_id || 'map',
    position: {
      x: Number(position.x ?? 0),
      y: Number(position.y ?? 0),
      z: Number(position.z ?? 0),
    },
    orientation: orientation
      ? {
          x: Number(orientation.x ?? 0),
          y: Number(orientation.y ?? 0),
          z: Number(orientation.z ?? 0),
          w: Number(orientation.w ?? 1),
        }
      : null,
  };
}

function assertPoseWithinBounds(pose) {
  const x = Number(pose?.position?.x);
  const y = Number(pose?.position?.y);
  if (
    !Number.isFinite(x) ||
    !Number.isFinite(y) ||
    x < houseSafeBounds.minX ||
    x > houseSafeBounds.maxX ||
    y < houseSafeBounds.minY ||
    y > houseSafeBounds.maxY
  ) {
    throw new Error(
      `Target pose is outside safe bounds. Requested x=${x}, y=${y}, allowed x[${houseSafeBounds.minX}, ${houseSafeBounds.maxX}] y[${houseSafeBounds.minY}, ${houseSafeBounds.maxY}].`
    );
  }
}

function summarizeGoalStatus(goalId, status, extra = {}) {
  return {
    goal_id: goalId || status?.goal_id || null,
    status: status?.status || extra.status || 'unknown',
    done: Boolean(status?.done),
    message: extra.message || status?.message || '',
    feedback: status?.feedback || null,
    result: status?.result || null,
    updated_at: status?.updated_at || null,
    recommended_wait_sec:
      extra.recommended_wait_sec ?? recommendedWaitSeconds(status),
    latest_pose: extra.latest_pose ?? null,
  };
}

function formatGoalId(goalId) {
  if (!goalId) return 'unknown';
  return goalId.length > 12 ? `${goalId.slice(0, 8)}...` : goalId;
}

function formatPoseSummary(pose) {
  if (!pose?.position) return 'pose unavailable';
  return `x=${Number(pose.position.x ?? 0).toFixed(2)}, y=${Number(pose.position.y ?? 0).toFixed(2)}, yaw=${yawFromQuaternion(pose.orientation || {}).toFixed(2)} rad`;
}

function safeJson(value) {
  try {
    return JSON.stringify(value);
  } catch {
    return String(value);
  }
}

function debugLog(scope, event, details = null) {
  const prefix = `[debug][${scope}] ${event}`;
  if (!details || (typeof details === 'object' && Object.keys(details).length === 0)) {
    console.log(prefix);
    return;
  }
  console.log(`${prefix} ${safeJson(details)}`);
}

function getSession(sessionId) {
  if (sessionId && sessions.has(sessionId)) {
    return sessions.get(sessionId);
  }
  const id = sessionId || crypto.randomUUID();
  const session = {
    id,
    messages: [],
    goalStatuses: new Map(),
    latestGoalId: null,
    latestRobotPose: null,
  };
  sessions.set(id, session);
  return session;
}

function statusUrl(goalId) {
  return `${goalPublisherBase}/${encodeURIComponent(goalId)}`;
}

async function pollGoalStatus(goalId) {
  const response = await fetch(statusUrl(goalId), { method: 'GET' });
  let payload = {};
  try {
    payload = await response.json();
  } catch {
    payload = { error: 'Invalid JSON from goal publisher.' };
  }
  if (!response.ok) {
    throw new Error(payload.error || payload.message || `Goal status error (${response.status})`);
  }
  return payload;
}

async function pollCurrentRobotPose() {
  const response = await fetch(`${goalServiceRoot}/robot_pose`, { method: 'GET' });
  let payload = {};
  try {
    payload = await response.json();
  } catch {
    payload = { error: 'Invalid JSON from goal publisher.' };
  }
  if (!response.ok) {
    throw new Error(payload.error || payload.message || `Robot pose error (${response.status})`);
  }
  return payload;
}

async function getLatestRobotPose(session) {
  try {
    const pose = await pollCurrentRobotPose();
    session.latestRobotPose = pose;
    return pose;
  } catch {
    return session.latestRobotPose || null;
  }
}

async function submitGoalBody(session, body) {
  const response = await fetch(goalPublisherBase, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  let payload = {};
  try {
    payload = await response.json();
  } catch {
    payload = { message: 'No JSON response.' };
  }

  const summary = {
    accepted: Boolean(payload.accepted && response.ok),
    goal_id: payload.goal_id || null,
    status: payload.status || null,
    message: payload.message || payload.error || 'Unknown publisher response.',
  };

  if (summary.goal_id) {
    session.latestGoalId = summary.goal_id;
  }

  return summary;
}

async function pollGoalStatusSoon(session, goalId) {
  let lastError = null;
  for (let attempt = 0; attempt < initialStatusRetryCount; attempt += 1) {
    try {
      const status = await pollGoalStatus(goalId);
      session.goalStatuses.set(goalId, status);
      session.latestGoalId = goalId;
      return status;
    } catch (error) {
      lastError = error;
      if (attempt < initialStatusRetryCount - 1) {
        await sleep(initialStatusRetryDelayMs);
      }
    }
  }
  throw lastError || new Error('Unable to poll goal status.');
}

async function waitForGoalTerminal(session, goalId, initialStatus = null) {
  const startedAt = Date.now();
  let status = initialStatus;
  let consecutiveErrors = 0;

  if (status) {
    session.goalStatuses.set(goalId, status);
    session.latestGoalId = goalId;
  }

  while (Date.now() - startedAt <= maxGoalWaitMs) {
    if (status && isTerminalGoalStatus(status)) {
      const latestPose = await getLatestRobotPose(session);
      return {
        ok: goalStatusSucceeded(status),
        status,
        latestPose,
        waitedSec: Math.max(1, Math.round((Date.now() - startedAt) / 1000)),
        error: null,
      };
    }

    await sleep(goalPollIntervalMs);

    try {
      status = await pollGoalStatus(goalId);
      session.goalStatuses.set(goalId, status);
      session.latestGoalId = goalId;
      consecutiveErrors = 0;
    } catch (error) {
      consecutiveErrors += 1;
      if (consecutiveErrors >= maxStatusErrorRetries) {
        return {
          ok: false,
          status,
          latestPose: null,
          waitedSec: Math.max(1, Math.round((Date.now() - startedAt) / 1000)),
          error: `Goal status polling failed repeatedly: ${error.message}`,
        };
      }
    }
  }

  return {
    ok: false,
    status,
    latestPose: null,
    waitedSec: Math.round(maxGoalWaitMs / 1000),
    error: 'Timed out waiting for the robot to reach the goal.',
  };
}

function computeRelativeTargetPose(currentPose, relativeMove) {
  if (!currentPose?.position) {
    throw new Error('Current pose is unavailable; cannot compute relative move.');
  }

  const direction = relativeMove?.direction;
  const meters = Number(relativeMove?.meters);
  if (!direction || !Number.isFinite(meters) || meters <= 0) {
    throw new Error('Relative move is invalid.');
  }

  const yaw = yawFromQuaternion(currentPose.orientation || {});
  let dx = 0;
  let dy = 0;

  if (direction === 'forward') {
    dx = meters * Math.cos(yaw);
    dy = meters * Math.sin(yaw);
  } else if (direction === 'backward') {
    dx = -meters * Math.cos(yaw);
    dy = -meters * Math.sin(yaw);
  } else if (direction === 'left') {
    dx = -meters * Math.sin(yaw);
    dy = meters * Math.cos(yaw);
  } else if (direction === 'right') {
    dx = meters * Math.sin(yaw);
    dy = -meters * Math.cos(yaw);
  } else {
    throw new Error(`Unsupported relative move direction: ${direction}`);
  }

  return sanitizePose({
    frame_id: currentPose.frame_id || 'map',
    position: {
      x: Number(currentPose.position.x ?? 0) + dx,
      y: Number(currentPose.position.y ?? 0) + dy,
      z: Number(currentPose.position.z ?? 0),
    },
    orientation: currentPose.orientation || quaternionFromYaw(yaw),
  });
}

function computeRotatedTargetPose(currentPose, thetaRadians) {
  if (!currentPose?.position) {
    throw new Error('Current pose is unavailable; cannot compute rotation.');
  }

  if (!Number.isFinite(thetaRadians)) {
    throw new Error('Rotation angle is invalid.');
  }

  const currentYaw = yawFromQuaternion(currentPose.orientation || {});
  const targetYaw = normalizeYaw(currentYaw + thetaRadians);

  return sanitizePose({
    frame_id: currentPose.frame_id || 'map',
    position: {
      x: Number(currentPose.position.x ?? 0),
      y: Number(currentPose.position.y ?? 0),
      z: Number(currentPose.position.z ?? 0),
    },
    orientation: quaternionFromYaw(targetYaw),
  });
}

function buildPlanStepFailure(step, detail, error, latestPose = null) {
  return {
    ok: false,
    step: step.step,
    label: step.label,
    kind: step.kind,
    detail,
    goal_id: null,
    goal_ids: [],
    segment_count: 0,
    requested_pose: null,
    final_status: null,
    latest_pose: latestPose,
    duration_sec: 0,
    error,
  };
}

async function executeNavigationStep(session, step, pose, detail) {
  const startedAt = Date.now();
  let sanitizedPose = null;
  debugLog('mission', 'navigation_step_start', {
    sessionId: session.id,
    step: step.step,
    kind: step.kind,
    label: step.label,
    detail,
  });

  if (!pose) {
    const result = {
      ok: false,
      step: step.step,
      label: step.label,
      kind: step.kind,
      detail,
      goal_id: null,
      goal_ids: [],
      segment_count: 0,
      requested_pose: null,
      final_status: null,
      latest_pose: null,
      duration_sec: 0,
      error: 'Planned navigation step is missing an explicit pose.',
    };
    debugLog('mission', 'navigation_step_result', {
      sessionId: session.id,
      step: result.step,
      ok: result.ok,
      error: result.error,
    });
    return result;
  }

  try {
    sanitizedPose = sanitizePose(pose);
    assertPoseWithinBounds(sanitizedPose);
  } catch (error) {
    const result = {
      ok: false,
      step: step.step,
      label: step.label,
      kind: step.kind,
      detail,
      goal_id: null,
      goal_ids: [],
      segment_count: 0,
      requested_pose: sanitizedPose,
      final_status: null,
      latest_pose: null,
      duration_sec: 0,
      error: error.message,
    };
    debugLog('mission', 'navigation_step_result', {
      sessionId: session.id,
      step: result.step,
      ok: result.ok,
      error: result.error,
      requestedPose: result.requested_pose,
    });
    return result;
  }

  const submission = await submitGoalBody(session, { pose: sanitizedPose });
  debugLog('mission', 'goal_submitted', {
    sessionId: session.id,
    step: step.step,
    label: step.label,
    goalId: submission.goal_id,
    accepted: submission.accepted,
    status: submission.status,
    requestedPose: sanitizedPose,
  });
  if (!submission.accepted || !submission.goal_id) {
    const result = {
      ok: false,
      step: step.step,
      label: step.label,
      kind: step.kind,
      detail,
      goal_id: submission.goal_id,
      goal_ids: submission.goal_id ? [submission.goal_id] : [],
      segment_count: 1,
      requested_pose: sanitizedPose,
      final_status: summarizeGoalStatus(submission.goal_id, null, {
        status: submission.status || 'rejected',
        message: submission.message,
        recommended_wait_sec: null,
      }),
      latest_pose: null,
      duration_sec: Math.max(1, Math.round((Date.now() - startedAt) / 1000)),
      error: submission.message,
    };
    debugLog('mission', 'navigation_step_result', {
      sessionId: session.id,
      step: result.step,
      ok: result.ok,
      goalId: result.goal_id,
      error: result.error,
    });
    return result;
  }

  let initialStatus = null;
  try {
    initialStatus = await pollGoalStatusSoon(session, submission.goal_id);
  } catch {
    initialStatus = null;
  }

  const terminal = await waitForGoalTerminal(session, submission.goal_id, initialStatus);
  const finalStatus = terminal.status
    ? summarizeGoalStatus(submission.goal_id, terminal.status, {
        latest_pose: terminal.latestPose,
      })
    : summarizeGoalStatus(submission.goal_id, null, {
        status: submission.status || 'accepted',
        message: terminal.error || submission.message,
        latest_pose: null,
      });

  const result = {
    ok: terminal.ok,
    step: step.step,
    label: step.label,
    kind: step.kind,
    detail,
    goal_id: submission.goal_id,
    goal_ids: submission.goal_id ? [submission.goal_id] : [],
    segment_count: 1,
    requested_pose: sanitizedPose,
    initial_status: initialStatus
      ? summarizeGoalStatus(submission.goal_id, initialStatus)
      : null,
    final_status: finalStatus,
    latest_pose: terminal.latestPose,
    duration_sec: Math.max(1, Math.round((Date.now() - startedAt) / 1000)),
    error: terminal.ok ? null : terminal.error || finalStatus.message || 'Goal execution failed.',
  };
  debugLog('mission', 'navigation_step_result', {
    sessionId: session.id,
    step: result.step,
    ok: result.ok,
    goalId: result.goal_id,
    status: result.final_status?.status || null,
    durationSec: result.duration_sec,
    latestPose: result.latest_pose ? formatPoseSummary(result.latest_pose) : null,
    error: result.error,
  });
  return result;
}

function buildMissionFailure(plan, results, missionStartedAt, failedStep, finalPose) {
  return {
    ok: false,
    total_steps: plan.steps.length,
    completed_steps: results.filter((entry) => entry.ok).length,
    steps: results,
    final_pose: finalPose || null,
    duration_sec: Math.max(1, Math.round((Date.now() - missionStartedAt) / 1000)),
    failed_step: failedStep,
  };
}

async function executeRotationStep(session, step, rotation, currentPose = null) {
  const startedAt = Date.now();
  let pose = currentPose || (await getLatestRobotPose(session));
  debugLog('mission', 'rotation_step_start', {
    sessionId: session.id,
    step: step.step,
    label: step.label,
    rotation,
    currentPose: pose ? formatPoseSummary(pose) : null,
  });

  if (!pose) {
    const result = buildPlanStepFailure(
      step,
      'rotation',
      'Current robot pose is unavailable; cannot compute the rotation.',
      null
    );
    debugLog('mission', 'rotation_step_result', {
      sessionId: session.id,
      step: result.step,
      ok: result.ok,
      error: result.error,
    });
    return result;
  }

  let thetaRadians = 0;
  let segments = [];
  try {
    thetaRadians = rotationToRadians(rotation);
    segments = splitRotationRadians(thetaRadians);
  } catch (error) {
    const result = buildPlanStepFailure(step, 'rotation', error.message, pose);
    debugLog('mission', 'rotation_step_result', {
      sessionId: session.id,
      step: result.step,
      ok: result.ok,
      error: result.error,
    });
    return result;
  }

  if (!segments.length) {
    const result = {
      ok: true,
      step: step.step,
      label: step.label,
      kind: step.kind,
      detail: 'rotation noop',
      goal_id: null,
      goal_ids: [],
      segment_count: 0,
      requested_pose: sanitizePose(pose),
      final_status: {
        goal_id: null,
        status: 'succeeded',
        done: true,
        message: 'Requested rotation is effectively zero; no motion sent.',
        feedback: null,
        result: null,
        updated_at: null,
        recommended_wait_sec: 0,
        latest_pose: sanitizePose(pose),
      },
      latest_pose: sanitizePose(pose),
      duration_sec: Math.max(1, Math.round((Date.now() - startedAt) / 1000)),
      error: null,
    };
    debugLog('mission', 'rotation_step_result', {
      sessionId: session.id,
      step: result.step,
      ok: result.ok,
      durationSec: result.duration_sec,
      latestPose: result.latest_pose ? formatPoseSummary(result.latest_pose) : null,
    });
    return result;
  }

  const segmentResults = [];
  for (let index = 0; index < segments.length; index += 1) {
    const segmentTheta = segments[index];
    debugLog('mission', 'rotation_segment_start', {
      sessionId: session.id,
      step: step.step,
      segment: index + 1,
      totalSegments: segments.length,
      rotation: formatRotationSummary(segmentTheta),
      currentPose: pose ? formatPoseSummary(pose) : null,
    });
    let targetPose = null;
    try {
      targetPose = computeRotatedTargetPose(pose, segmentTheta);
    } catch (error) {
      const failure = buildPlanStepFailure(
        step,
        `${formatRotationSummary(segmentTheta)} rotation`,
        error.message,
        pose
      );
      segmentResults.push(failure);
      return {
        ...failure,
        goal_ids: segmentResults.flatMap((entry) => entry.goal_ids || []),
        segment_count: segmentResults.length,
        duration_sec: Math.max(1, Math.round((Date.now() - startedAt) / 1000)),
      };
    }

    const segmentResult = await executeNavigationStep(
      session,
      step,
      targetPose,
      `${formatRotationSummary(segmentTheta)} rotation segment ${index + 1}/${segments.length}`
    );
    segmentResults.push(segmentResult);

    if (!segmentResult.ok) {
      const result = {
        ok: false,
        step: step.step,
        label: step.label,
        kind: step.kind,
        detail: `${formatRotationSummary(thetaRadians)} rotation`,
        goal_id: segmentResult.goal_id,
        goal_ids: segmentResults.flatMap((entry) => entry.goal_ids || []),
        segment_count: segmentResults.length,
        requested_pose: segmentResult.requested_pose,
        final_status: segmentResult.final_status,
        latest_pose: segmentResult.latest_pose || pose,
        duration_sec: Math.max(1, Math.round((Date.now() - startedAt) / 1000)),
        error: segmentResult.error,
      };
      debugLog('mission', 'rotation_step_result', {
        sessionId: session.id,
        step: result.step,
        ok: result.ok,
        goalIds: result.goal_ids,
        durationSec: result.duration_sec,
        error: result.error,
      });
      return result;
    }

    pose = segmentResult.latest_pose || (await getLatestRobotPose(session)) || pose;
  }

  const finalSegment = segmentResults.at(-1) || null;
  const result = {
    ok: true,
    step: step.step,
    label: step.label,
    kind: step.kind,
    detail: `${formatRotationSummary(thetaRadians)} rotation`,
    goal_id: finalSegment?.goal_id || null,
    goal_ids: segmentResults.flatMap((entry) => entry.goal_ids || []),
    segment_count: segmentResults.length,
    requested_pose: finalSegment?.requested_pose || null,
    final_status: finalSegment?.final_status || null,
    latest_pose: pose,
    duration_sec: Math.max(1, Math.round((Date.now() - startedAt) / 1000)),
    error: null,
  };
  debugLog('mission', 'rotation_step_result', {
    sessionId: session.id,
    step: result.step,
    ok: result.ok,
    goalIds: result.goal_ids,
    durationSec: result.duration_sec,
    latestPose: result.latest_pose ? formatPoseSummary(result.latest_pose) : null,
  });
  return result;
}

async function executeIdleWaitStep(session, step, waitConfig, currentPose = null) {
  const startedAt = Date.now();
  let seconds = 0;
  debugLog('mission', 'wait_step_start', {
    sessionId: session.id,
    step: step.step,
    label: step.label,
    requestedSeconds: waitConfig?.seconds ?? null,
    currentPose: currentPose ? formatPoseSummary(currentPose) : null,
  });

  try {
    seconds = clampIdleWaitSeconds(Number(waitConfig?.seconds));
  } catch (error) {
    const result = buildPlanStepFailure(step, 'wait', error.message, currentPose);
    debugLog('mission', 'wait_step_result', {
      sessionId: session.id,
      step: result.step,
      ok: result.ok,
      error: result.error,
    });
    return result;
  }

  await sleep(seconds * 1000);
  const latestPose = (await getLatestRobotPose(session)) || currentPose || null;

  const result = {
    ok: true,
    step: step.step,
    label: step.label,
    kind: step.kind,
    detail: `wait ${seconds}s`,
    goal_id: null,
    goal_ids: [],
    segment_count: 0,
    requested_pose: currentPose ? sanitizePose(currentPose) : null,
    final_status: {
      goal_id: null,
      status: 'succeeded',
      done: true,
      message: `Waited in place for ${seconds} seconds.`,
      feedback: null,
      result: null,
      updated_at: null,
      recommended_wait_sec: 0,
      latest_pose: latestPose,
    },
    latest_pose: latestPose,
    duration_sec: Math.max(1, Math.round((Date.now() - startedAt) / 1000)),
    error: null,
  };
  debugLog('mission', 'wait_step_result', {
    sessionId: session.id,
    step: result.step,
    ok: result.ok,
    waitedSec: seconds,
    durationSec: result.duration_sec,
    latestPose: result.latest_pose ? formatPoseSummary(result.latest_pose) : null,
  });
  return result;
}

async function executeMissionPlan(session, plan) {
  const results = [];
  let currentPose = await getLatestRobotPose(session);
  const missionStartedAt = Date.now();
  debugLog('planner', 'mission_execution_start', {
    sessionId: session.id,
    totalSteps: plan.steps.length,
    summary: plan.summary,
    currentPose: currentPose ? formatPoseSummary(currentPose) : null,
  });

  for (const step of plan.steps) {
    debugLog('planner', 'mission_step_dispatch', {
      sessionId: session.id,
      step: step.step,
      kind: step.kind,
      label: step.label,
    });
    if (step.kind === 'navigate_pose') {
      const result = await executeNavigationStep(session, step, step.pose, step.label);
      results.push(result);
      if (!result.ok) {
        const failure = buildMissionFailure(plan, results, missionStartedAt, result, result.latest_pose || currentPose);
        debugLog('planner', 'mission_execution_result', {
          sessionId: session.id,
          ok: failure.ok,
          completedSteps: failure.completed_steps,
          totalSteps: failure.total_steps,
          failedStep: failure.failed_step?.step || null,
          durationSec: failure.duration_sec,
        });
        return failure;
      }
      currentPose = result.latest_pose || (await getLatestRobotPose(session)) || currentPose;
      continue;
    }

    if (step.kind === 'move_relative') {
      currentPose = await getLatestRobotPose(session);
      if (!currentPose) {
        const failure = buildPlanStepFailure(
          step,
          step.relative_move ? `${step.relative_move.direction} ${step.relative_move.meters}m` : 'relative move',
          'Current robot pose is unavailable; cannot compute the relative move.',
          null
        );
        results.push(failure);
        return buildMissionFailure(plan, results, missionStartedAt, failure, null);
      }

      let targetPose = null;
      try {
        targetPose = computeRelativeTargetPose(currentPose, step.relative_move);
      } catch (error) {
        const failure = buildPlanStepFailure(
          step,
          step.relative_move ? `${step.relative_move.direction} ${step.relative_move.meters}m` : 'relative move',
          error.message,
          currentPose
        );
        results.push(failure);
        return buildMissionFailure(plan, results, missionStartedAt, failure, currentPose);
      }

      const detail = step.relative_move
        ? `${step.relative_move.direction} ${step.relative_move.meters}m`
        : step.label;
      const result = await executeNavigationStep(session, step, targetPose, detail);
      results.push(result);
      if (!result.ok) {
        const failure = buildMissionFailure(plan, results, missionStartedAt, result, result.latest_pose || currentPose);
        debugLog('planner', 'mission_execution_result', {
          sessionId: session.id,
          ok: failure.ok,
          completedSteps: failure.completed_steps,
          totalSteps: failure.total_steps,
          failedStep: failure.failed_step?.step || null,
          durationSec: failure.duration_sec,
        });
        return failure;
      }
      currentPose = result.latest_pose || (await getLatestRobotPose(session)) || currentPose;
      continue;
    }

    if (step.kind === 'rotate_theta') {
      const result = await executeRotationStep(session, step, step.rotation, currentPose);
      results.push(result);
      if (!result.ok) {
        const failure = buildMissionFailure(plan, results, missionStartedAt, result, result.latest_pose || currentPose);
        debugLog('planner', 'mission_execution_result', {
          sessionId: session.id,
          ok: failure.ok,
          completedSteps: failure.completed_steps,
          totalSteps: failure.total_steps,
          failedStep: failure.failed_step?.step || null,
          durationSec: failure.duration_sec,
        });
        return failure;
      }
      currentPose = result.latest_pose || (await getLatestRobotPose(session)) || currentPose;
      continue;
    }

    if (step.kind === 'wait_duration') {
      const result = await executeIdleWaitStep(session, step, step.wait, currentPose);
      results.push(result);
      if (!result.ok) {
        const failure = buildMissionFailure(plan, results, missionStartedAt, result, result.latest_pose || currentPose);
        debugLog('planner', 'mission_execution_result', {
          sessionId: session.id,
          ok: failure.ok,
          completedSteps: failure.completed_steps,
          totalSteps: failure.total_steps,
          failedStep: failure.failed_step?.step || null,
          durationSec: failure.duration_sec,
        });
        return failure;
      }
      currentPose = result.latest_pose || currentPose;
      continue;
    }

    const failure = buildPlanStepFailure(
      step,
      step.label,
      `Unsupported planned step kind: ${step.kind}`,
      currentPose
    );
    results.push(failure);
    const missionFailure = buildMissionFailure(plan, results, missionStartedAt, failure, currentPose);
    debugLog('planner', 'mission_execution_result', {
      sessionId: session.id,
      ok: missionFailure.ok,
      completedSteps: missionFailure.completed_steps,
      totalSteps: missionFailure.total_steps,
      failedStep: missionFailure.failed_step?.step || null,
      durationSec: missionFailure.duration_sec,
    });
    return missionFailure;
  }

  const success = {
    ok: true,
    total_steps: plan.steps.length,
    completed_steps: results.length,
    steps: results,
    final_pose: currentPose || null,
    duration_sec: Math.max(1, Math.round((Date.now() - missionStartedAt) / 1000)),
    failed_step: null,
  };
  debugLog('planner', 'mission_execution_result', {
    sessionId: session.id,
    ok: success.ok,
    completedSteps: success.completed_steps,
    totalSteps: success.total_steps,
    durationSec: success.duration_sec,
    finalPose: success.final_pose ? formatPoseSummary(success.final_pose) : null,
  });
  return success;
}

function formatMissionExecutionResult(plan, execution) {
  const lines = [];

  if (execution.ok) {
    lines.push(
      `Mission complete. Executed ${execution.completed_steps}/${execution.total_steps} planned steps in ${execution.duration_sec}s.`
    );
  } else {
    lines.push(
      `Mission failed at step ${execution.failed_step?.step || execution.completed_steps + 1}/${execution.total_steps} after ${execution.duration_sec}s.`
    );
    if (execution.failed_step?.label) {
      lines.push(`Failed step: ${execution.failed_step.label}.`);
    }
    if (execution.failed_step?.error) {
      lines.push(`Reason: ${execution.failed_step.error}`);
    }
  }

  if (plan.summary) {
    lines.push(`Plan: ${plan.summary}`);
  }

  for (const step of execution.steps) {
    const state = step.ok ? 'succeeded' : 'failed';
    const goalText = step.goal_id ? `goal ${formatGoalId(step.goal_id)}` : 'no goal id';
    const segmentText =
      Number(step.segment_count) > 1 ? `, ${step.segment_count} rotation goals` : '';
    const tail = step.latest_pose ? `, final pose ${formatPoseSummary(step.latest_pose)}` : '';
    lines.push(
      `${step.step}. ${step.label}: ${state} (${goalText}${segmentText}, ${step.duration_sec}s${tail ? tail : ''}).`
    );
  }

  if (execution.final_pose) {
    lines.push(`Final pose: ${formatPoseSummary(execution.final_pose)}.`);
  }

  return lines.join('\n');
}

function formatConversationHistory(messages) {
  if (!Array.isArray(messages) || messages.length === 0) {
    return 'No prior conversation history.';
  }

  return messages
    .map((entry, index) => {
      const role = String(entry?.role || 'unknown').toUpperCase();
      const content = typeof entry?.content === 'string' ? entry.content : JSON.stringify(entry?.content ?? '');
      return `${index + 1}. ${role}: ${content}`;
    })
    .join('\n');
}

async function composeMissionExecutionReply({
  session,
  userMessage,
  plan,
  execution,
  livePoseContext,
  houseContext,
}) {
  const fallback = formatMissionExecutionResult(plan, execution);
  const prompt = [
    {
      role: 'system',
      content:
        'You are the final response writer for a robot control assistant. ' +
        'A deterministic executor has already run the mission. Do not invent tool calls, extra actions, or successes that are not in the execution data. ' +
        'Use the conversation history and the execution result to answer naturally and specifically. ' +
        'If the mission succeeded, confirm completion, mention notable steps, and include the final pose if available. ' +
        'If the mission failed, clearly say what completed, where it failed, and the reported reason. ' +
        'Do not mention internal implementation details like JSON keys unless the user would benefit from a value such as a goal id. ' +
        'Keep the response concise but not generic.',
    },
    {
      role: 'user',
      content:
        `Latest user request:\n${userMessage}\n\n` +
        `Conversation history:\n${formatConversationHistory(session?.messages || [])}\n\n` +
        `Planning context:\n${houseContext}\n${livePoseContext}\n\n` +
        `Planner output:\n${JSON.stringify(plan, null, 2)}\n\n` +
        `Execution result:\n${JSON.stringify(execution, null, 2)}\n\n` +
        `Deterministic fallback summary:\n${fallback}`,
    },
  ];

  try {
    const response = await llm.invoke(prompt);
    const text = extractText(response?.content);
    return text || fallback;
  } catch (error) {
    console.warn('Mission response composer fallback:', error.message);
    return fallback;
  }
}

function buildGeneralSystemPrompt(livePoseContext, houseContext) {
  return (
    'You are a helpful assistant. ' +
    'If the user asks to move the robot, call assign_goal_pose with explicit numeric map pose values only (never use pose_name). ' +
    'For relative movement requests (e.g. forward/back/left/right by meters), infer the target absolute map pose from the latest known robot pose and orientation, then call assign_goal_pose with that computed pose. ' +
    'For in-place rotation requests, call rotate_theta_angles. Use positive theta for left/counterclockwise rotations and negative theta for right/clockwise rotations. If the rotation angle is missing, ask a clarifying question. ' +
    'For user-requested dwell or hold-position requests, call wait_for_duration with the requested number of seconds. ' +
    'If robot pose is unavailable, call check_current_position first. ' +
    'After assign_goal_pose, normally answer with the returned acceptance and initial status. ' +
    'Only call wait_a_moment if the user explicitly asks you to wait for the robot to finish or confirm arrival in the same turn. ' +
    'If the user asks for progress, ETA, latest state, or if the robot reached the goal, call check_goal_status. ' +
    'If the user asks where the robot is now, call check_current_position. ' +
    'Never send goals outside house safe bounds. ' +
    'If details are ambiguous, ask a clarifying question. ' +
    `If movement is not requested, answer directly. ${knownDestinationsGuide} ${orientationRule} ${houseContext} ${livePoseContext}`
  );
}

async function planMission(message, livePoseContext, houseContext) {
  const plannerPrompt = [
    {
      role: 'system',
      content:
        'You are a robot mission planner. Decide whether a user request should go directly to the normal agent, should execute as a deterministic multi-step mission plan, or needs clarification. ' +
        'Use route="execute_plan" only for compound or sequential robot-action tasks with more than one action, such as requests containing "then", "after", "next", multiple movement actions, or explicit waits between actions. ' +
        'Use route="direct_agent" for single-step movements, single-step waits, status questions, current-pose questions, or ordinary chat. ' +
        'Use route="clarify" when the request is ambiguous or unsafe. ' +
        'For execute_plan, convert named destinations A-F into explicit numeric map poses using the known destinations guide, and express each motion step as either navigate_pose, move_relative, rotate_theta, or wait_duration. ' +
        'For move_relative, use only directions forward, backward, left, or right. ' +
        'For rotate_theta, store {theta, unit}. Positive theta means left/counterclockwise. Negative theta means right/clockwise. If the user requests a turn or rotation without a numeric angle, use route="clarify". ' +
        `For wait_duration, store {seconds}. Convert minutes to seconds. If the user requests a wait without a duration, use route="clarify". Maximum wait per step is ${maxIdleWaitSeconds} seconds. ` +
        'Set unused step fields to null. ' +
        'Return steps in execution order with 1-based step numbers. ' +
        'Keep response short. If route is execute_plan, response should be a short acknowledgement of the planned mission.',
    },
    {
      role: 'user',
      content:
        `User request: ${message}\n` +
        `${knownDestinationsGuide}\n` +
        `${orientationRule}\n` +
        `${houseContext}\n` +
        `${livePoseContext}`,
    },
  ];

  return missionPlanner.invoke(plannerPrompt);
}

function createSessionAgent(session) {
  const assignGoalPose = tool(
    async (input) => {
      const { pose } = input || {};
      if (!pose) {
        return 'assign_goal_pose_result: {"accepted":false,"message":"missing pose; named goals are disabled"}';
      }

      let sanitizedPose = null;
      try {
        sanitizedPose = sanitizePose(pose);
        assertPoseWithinBounds(sanitizedPose);
      } catch (error) {
        return `assign_goal_pose_result: ${JSON.stringify({
          accepted: false,
          goal_id: null,
          status: 'rejected',
          done: false,
          message: error.message,
          feedback: null,
          result: null,
          updated_at: null,
          recommended_wait_sec: null,
          latest_pose: null,
        })}`;
      }

      const submission = await submitGoalBody(session, { pose: sanitizedPose });
      if (!submission.accepted || !submission.goal_id) {
        return `assign_goal_pose_result: ${JSON.stringify({
          accepted: false,
          goal_id: submission.goal_id,
          status: submission.status || 'rejected',
          done: false,
          message: submission.message,
          feedback: null,
          result: null,
          updated_at: null,
          recommended_wait_sec: null,
          latest_pose: null,
        })}`;
      }

      try {
        const status = await pollGoalStatusSoon(session, submission.goal_id);
        let latestPose = null;
        if (isTerminalGoalStatus(status)) {
          latestPose = await getLatestRobotPose(session);
        }

        return `assign_goal_pose_result: ${JSON.stringify({
          accepted: true,
          ...summarizeGoalStatus(submission.goal_id, status, {
            message: status.message || submission.message,
            latest_pose: latestPose,
          }),
        })}`;
      } catch (error) {
        return `assign_goal_pose_result: ${JSON.stringify({
          accepted: true,
          goal_id: submission.goal_id,
          status: submission.status || 'accepted',
          done: false,
          message: `${submission.message} Initial status poll failed: ${error.message}`,
          feedback: null,
          result: null,
          updated_at: null,
          recommended_wait_sec: defaultWaitSeconds,
          latest_pose: null,
        })}`;
      }
    },
    {
      name: 'assign_goal_pose',
      description:
        'Send a navigation goal to the robot using explicit numeric pose values in map frame. The tool polls shortly after submission and returns goal_id, current status, and recommended_wait_sec.',
      schema: z.object({
        pose_name: z
          .string()
          .nullable()
          .describe('Deprecated. Do not use. Pass explicit pose values instead.'),
        pose: explicitPoseSchema.nullable(),
      }),
    }
  );

  const rotateThetaAngles = tool(
    async (input) => {
      const rotation = {
        theta: input?.theta,
        unit: input?.unit || 'radians',
      };

      let thetaRadians = 0;
      try {
        thetaRadians = rotationToRadians(rotation);
      } catch (error) {
        return `rotate_theta_angles_result: ${JSON.stringify({
          ok: false,
          message: error.message,
          goal_ids: [],
          segment_count: 0,
          latest_pose: null,
        })}`;
      }

      const syntheticStep = {
        step: 1,
        label: `Rotate ${formatRotationSummary(thetaRadians)}`,
        kind: 'rotate_theta',
      };
      const result = await executeRotationStep(session, syntheticStep, rotation);

      return `rotate_theta_angles_result: ${JSON.stringify({
        ok: result.ok,
        requested_theta: {
          radians: thetaRadians,
          degrees: radiansToDegrees(thetaRadians),
        },
        message: result.ok
          ? `Rotation complete after ${result.segment_count} segment(s).`
          : result.error || 'Rotation failed.',
        goal_ids: result.goal_ids || [],
        segment_count: result.segment_count || 0,
        final_status: result.final_status,
        latest_pose: result.latest_pose || null,
      })}`;
    },
    {
      name: 'rotate_theta_angles',
      description:
        'Rotate the robot in place around its current center. Positive theta rotates left/counterclockwise and negative theta rotates right/clockwise. Large turns are split into <=180-degree segments so a 270-degree request keeps the intended direction.',
      schema: z.object({
        theta: z.number().describe('Requested rotation angle. Positive is left/counterclockwise; negative is right/clockwise.'),
        unit: z
          .enum(['radians', 'degrees'])
          .nullable()
          .describe('Unit of theta. Use degrees when the user specifies degrees, otherwise radians.'),
      }),
    }
  );

  const waitForDuration = tool(
    async (input) => {
      let seconds = 0;
      try {
        seconds = clampIdleWaitSeconds(Number(input?.seconds));
      } catch (error) {
        return `wait_for_duration_result: ${JSON.stringify({
          ok: false,
          message: error.message,
          waited_sec: 0,
          latest_pose: null,
        })}`;
      }

      await sleep(seconds * 1000);
      const latestPose = await getLatestRobotPose(session);

      return `wait_for_duration_result: ${JSON.stringify({
        ok: true,
        message: `Waited in place for ${seconds} seconds.`,
        waited_sec: seconds,
        latest_pose: latestPose || null,
      })}`;
    },
    {
      name: 'wait_for_duration',
      description:
        'Pause at the current place for a user-requested duration. Use for explicit hold-position or wait commands such as "wait 5 seconds".',
      schema: z.object({
        seconds: z
          .number()
          .min(1)
          .max(maxIdleWaitSeconds)
          .describe(`How many seconds to wait in place, capped at ${maxIdleWaitSeconds} seconds.`),
      }),
    }
  );

  const waitAMoment = tool(
    async (input) => {
      const requestedGoalId = String(input?.goal_id || '').trim();
      const fallbackGoalId = Array.from(session.goalStatuses.keys()).at(-1) || '';
      const goalId = requestedGoalId || session.latestGoalId || fallbackGoalId;

      if (!goalId) {
        return 'wait_a_moment_result: {"found":false,"message":"No active or previous goal found for this session."}';
      }

      const requestedSeconds = Number(input?.seconds);
      const seconds = Number.isFinite(requestedSeconds)
        ? Math.max(0, Math.min(maxWaitSeconds, Math.ceil(requestedSeconds)))
        : recommendedWaitSeconds(session.goalStatuses.get(goalId));

      if (seconds > 0) {
        await sleep(seconds * 1000);
      }

      let status = null;
      try {
        status = await pollGoalStatus(goalId);
        session.goalStatuses.set(goalId, status);
        session.latestGoalId = goalId;
      } catch (error) {
        status = session.goalStatuses.get(goalId) || null;
        if (!status) {
          return `wait_a_moment_result: ${JSON.stringify({
            found: false,
            goal_id: goalId,
            waited_sec: seconds,
            message: `Goal status is unavailable right now: ${error.message}`,
          })}`;
        }
      }

      let latestPose = null;
      if (isTerminalGoalStatus(status)) {
        latestPose = await getLatestRobotPose(session);
      }

      return `wait_a_moment_result: ${JSON.stringify({
        found: true,
        waited_sec: seconds,
        ...summarizeGoalStatus(goalId, status, { latest_pose: latestPose }),
      })}`;
    },
    {
      name: 'wait_a_moment',
      description:
        'Wait for a bounded number of seconds and then re-check a navigation goal. Use only when the user explicitly wants you to wait for completion in the same turn.',
      schema: z.object({
        goal_id: z
          .string()
          .nullable()
          .describe('Goal ID to wait on. If null, use the latest goal in this session.'),
        seconds: z
          .number()
          .min(0)
          .max(maxWaitSeconds)
          .nullable()
          .describe('How long to wait before polling again, capped to a safe maximum.'),
      }),
    }
  );

  const checkGoalStatus = tool(
    async (input) => {
      const goalIdInput = String(input?.goal_id || '').trim();
      const fallbackGoalId = Array.from(session.goalStatuses.keys()).at(-1) || '';
      const goalId = goalIdInput || session.latestGoalId || fallbackGoalId;

      if (!goalId) {
        return 'check_goal_status_result: {"found":false,"message":"No active or previous goal found for this session."}';
      }

      let status = null;
      try {
        status = await pollGoalStatus(goalId);
        session.goalStatuses.set(goalId, status);
        session.latestGoalId = goalId;
      } catch {
        status = session.goalStatuses.get(goalId) || null;
      }

      if (!status) {
        return `check_goal_status_result: {"found":false,"goal_id":"${goalId}","message":"Status is unavailable right now."}`;
      }

      let latestPose = null;
      if (isTerminalGoalStatus(status)) {
        latestPose = await getLatestRobotPose(session);
      }

      return `check_goal_status_result: ${JSON.stringify({
        found: true,
        ...summarizeGoalStatus(goalId, status, { latest_pose: latestPose }),
      })}`;
    },
    {
      name: 'check_goal_status',
      description:
        'Check the latest known status for a navigation goal. Use when the user asks for progress, ETA, or whether the robot has arrived.',
      schema: z.object({
        goal_id: z
          .string()
          .nullable()
          .describe('Goal ID to query. If null, use the latest goal in this session.'),
      }),
    }
  );

  const checkCurrentPosition = tool(
    async () => {
      const pose = await getLatestRobotPose(session);
      if (!pose) {
        return 'check_current_position_result: {"found":false,"message":"Current robot pose is unavailable right now."}';
      }

      return `check_current_position_result: ${JSON.stringify({
        found: true,
        frame_id: pose.frame_id || 'unknown',
        position: pose.position || null,
        orientation: pose.orientation || null,
        updated_at: pose.updated_at || null,
      })}`;
    },
    {
      name: 'check_current_position',
      description:
        'Get the robot current pose. Use when the user asks where the robot is now, current location, or current position.',
      schema: z.object({}),
    }
  );

  return createReactAgent({
    llm,
    tools: [assignGoalPose, rotateThetaAngles, waitForDuration, waitAMoment, checkGoalStatus, checkCurrentPosition],
  });
}

app.get('/health', (_req, res) => {
  res.json({ ok: true });
});

app.post('/chat', async (req, res) => {
  try {
    const { sessionId, message } = req.body || {};
    if (!message || typeof message !== 'string') {
      res.status(400).json({ error: 'Missing "message" string.' });
      return;
    }

    const session = getSession(sessionId);
    session.messages.push({ role: 'user', content: message });

    const livePose = await getLatestRobotPose(session);
    const livePoseContext = livePose
      ? `Latest known robot pose: frame=${livePose.frame_id || 'map'}, x=${Number(livePose.position?.x ?? 0).toFixed(3)}, y=${Number(livePose.position?.y ?? 0).toFixed(3)}, yaw=${yawFromQuaternion(livePose.orientation || {}).toFixed(3)} rad.`
      : 'Latest robot pose is currently unavailable; call check_current_position before planning relative motion.';
    const houseContext = `House interior is about ${houseSafeBounds.interiorWidthM}m x ${houseSafeBounds.interiorDepthM}m. Safe map-goal bounds are x[${houseSafeBounds.minX}, ${houseSafeBounds.maxX}] and y[${houseSafeBounds.minY}, ${houseSafeBounds.maxY}]. Never send goals outside these bounds.`;

    let plan = null;
    try {
      plan = await planMission(message, livePoseContext, houseContext);
      debugLog('planner', 'plan_output', {
        sessionId: session.id,
        route: plan?.route || null,
        summary: plan?.summary || '',
        steps: Array.isArray(plan?.steps)
          ? plan.steps.map((step) => ({
              step: step.step,
              kind: step.kind,
              label: step.label,
              relative_move: step.relative_move || null,
              rotation: step.rotation || null,
              wait: step.wait || null,
              pose: step.pose ? formatPoseSummary(step.pose) : null,
            }))
          : [],
      });
    } catch (error) {
      console.warn('Planner fallback to direct agent:', error.message);
      plan = {
        route: 'direct_agent',
        response: '',
        summary: '',
        steps: [],
      };
    }

    if (plan.route === 'clarify') {
      const clarification = plan.response || 'I need a bit more detail before I can execute that plan.';
      session.messages.push({ role: 'assistant', content: clarification });
      res.json({ sessionId: session.id, reply: clarification });
      return;
    }

    if (plan.route === 'execute_plan' && Array.isArray(plan.steps) && plan.steps.length > 1) {
      const execution = await executeMissionPlan(session, plan);
      const reply = await composeMissionExecutionReply({
        session,
        userMessage: message,
        plan,
        execution,
        livePoseContext,
        houseContext,
      });
      session.messages.push({ role: 'assistant', content: reply });
      res.json({ sessionId: session.id, reply });
      return;
    }

    const system = {
      role: 'system',
      content: buildGeneralSystemPrompt(livePoseContext, houseContext),
    };

    const agent = createSessionAgent(session);
    const result = await agent.invoke(
      { messages: [system, ...session.messages] },
      { recursionLimit: 12 }
    );

    const assistantMessage = [...(result.messages || [])]
      .reverse()
      .find((msg) => msg && typeof msg._getType === 'function' && msg._getType() === 'ai');
    const assistantText = extractText(assistantMessage?.content) || 'No response generated.';

    session.messages.push({ role: 'assistant', content: assistantText });

    res.json({ sessionId: session.id, reply: assistantText });
  } catch (error) {
    console.error('Chat error:', error);
    res.status(500).json({ error: 'Failed to generate a response.' });
  }
});

app.listen(port, () => {
  console.log(`Web chat server listening on http://localhost:${port}`);
});
