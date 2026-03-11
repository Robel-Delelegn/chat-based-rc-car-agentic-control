# Chat-Based RC Car Agentic Control

This project is a small full-stack control station for a robot or RC car that
can be commanded through natural language. A browser chat UI talks to a Node.js
server, and the server uses an OpenAI-powered planner/agent plus a ROS/Nav2 HTTP
bridge to send navigation goals, query goal status, and read the current robot
pose.

The current system supports:

- single-step commands such as moving to a waypoint or checking robot status
- deterministic multi-step execution for compound requests
- relative motion from the live robot pose
- in-place rotation with direction-preserving chunking for large turns
- explicit wait/dwell steps in the middle of a mission
- post-execution LLM summarization using the full mission context
- console debug logs for planner output and each deterministic execution step

## Architecture

```text
Browser UI
  -> GET /
  -> POST /chat

Express Server
  -> Mission planner (LLM structured output)
  -> ReAct agent for direct/single-step requests
  -> Deterministic executor for multi-step plans
  -> ROS/Nav2 goal bridge

ROS/Nav2 HTTP Bridge
  -> POST /goal
  -> GET /goal/:id
  -> GET /robot_pose
```

There are two main execution paths:

1. `direct_agent`
   Used for ordinary chat, single-step commands, and on-demand status/pose
   questions. The ReAct agent can call tools such as `assign_goal_pose`,
   `rotate_theta_angles`, `wait_for_duration`, `check_goal_status`, and
   `check_current_position`.

2. `execute_plan`
   Used for compound instructions such as:
   - "Go to A, wait five seconds, then move to F"
   - "Go to F, rotate 270 degrees right, then move to C"

   In this mode, the planner returns an ordered step list and the server
   executes it deterministically without handing each step back to the LLM.
   After execution finishes, the server makes one final LLM call to produce a
   natural response for the user from the full mission context.

## Key Capabilities

- Named destinations A-F are converted into explicit map-frame poses.
- Relative moves are computed from the current reported pose.
- `rotate_theta` steps keep the robot centered and modify only orientation.
- Large turns are split into smaller chunks so a requested 270-degree turn does
  not get satisfied as a shorter 90-degree turn in the opposite direction.
- `wait_duration` steps intentionally hold position for a requested time.
- Goal progress is queried on demand instead of being streamed continuously.
- Mission execution and planner output are logged to the console for debugging.

## Repository Layout

```text
server.js          Main backend, planner, agent tools, executor, API routes
public/index.html  Browser shell
public/app.js      Frontend behavior and chat interactions
public/style.css   Frontend styling
package.json       App metadata and dependencies
```

## Requirements

- Node.js 18+ recommended
- An OpenAI API key
- A reachable ROS/Nav2 goal bridge exposing:
  - `POST /goal`
  - `GET /goal/:id`
  - `GET /robot_pose`

## Configuration

Create a `.env` file in the project root. A starter file is included as
`.env.example`.

Environment variables:

- `OPENAI_API_KEY` required
- `OPENAI_MODEL` optional, default `gpt-5`
- `GOAL_PUBLISHER_URL` optional, default `http://localhost:8080/goal`
- `PORT` optional, default `3000`

## Quick Start

```bash
npm install
cp .env.example .env
npm start
```

Then open `http://localhost:3000`.

## Example Commands

- `Go to A`
- `Where is the robot now?`
- `Did it reach the last goal?`
- `Move 2 meters forward`
- `Rotate 90 degrees left`
- `Go to A, wait 5 seconds, then go to F`
- `Go to F, rotate 270 degrees right, then move to C`

## HTTP API

### `POST /chat`

Request:

```json
{
  "sessionId": "optional-session-id",
  "message": "Go to A, wait 5 seconds, then go to F"
}
```

Response:

```json
{
  "sessionId": "uuid",
  "reply": "Mission complete. The robot reached A, held position for 5 seconds, and then moved to F..."
}
```

### `GET /health`

Response:

```json
{
  "ok": true
}
```

## Planner and Executor

The planner produces one of three routes:

- `direct_agent`
- `execute_plan`
- `clarify`

The deterministic executor currently supports these step kinds:

- `navigate_pose`
- `move_relative`
- `rotate_theta`
- `wait_duration`

If a multi-step mission fails, execution stops at the failed step and the final
response is composed from:

- the user request
- the conversation history
- the planner output
- the execution result
- a deterministic fallback summary

## Debug Logging

The server prints structured debug logs to the console, including:

- planner output
- mission start
- step dispatch
- goal submission
- step result
- final mission outcome

Look for messages such as:

- `plan_output`
- `mission_execution_start`
- `mission_step_dispatch`
- `navigation_step_result`
- `rotation_step_result`
- `wait_step_result`
- `mission_execution_result`

## Current Limitations

- Sessions are stored in memory only.
- There is no authentication or authorization.
- There is no database or persistent mission store.
- Multi-step execution is synchronous, so the HTTP request remains open until
  the mission completes.
- Planner and response composition currently use the same LLM configured by
  `OPENAI_MODEL`.

## Safety Notes

- The server enforces configured safe map bounds before sending navigation
  goals.
- Sensitive files such as `.env` should not be committed.
- This repository is a prototype control surface and should be reviewed before
  use in any higher-risk environment.
