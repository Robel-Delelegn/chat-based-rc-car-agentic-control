const chatEl = document.getElementById('chat');
const form = document.getElementById('chat-form');
const input = document.getElementById('message');
const submitButton = form.querySelector('button[type="submit"]');
const sessionPillEl = document.getElementById('session-pill');
const connectionPillEl = document.getElementById('connection-pill');
const messageCountEl = document.getElementById('message-count');
const missionModeEl = document.getElementById('mission-mode');
const lastSignalEl = document.getElementById('last-signal');
const quickActionEls = document.querySelectorAll('[data-prompt]');

const sessionKey = 'web-chat-session-id';
let sessionId = localStorage.getItem(sessionKey);

function timeStamp() {
  return new Date().toLocaleTimeString([], {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit'
  });
}

function shortId(value, head = 6, tail = 4) {
  if (!value) return 'UNLINKED';
  if (value.length <= head + tail + 1) return value.toUpperCase();
  return `${value.slice(0, head).toUpperCase()}...${value.slice(-tail).toUpperCase()}`;
}

function setText(el, text) {
  if (el) {
    el.textContent = text;
  }
}

function setConnectionState(label, state = 'idle') {
  setText(connectionPillEl, label);
  if (connectionPillEl) {
    connectionPillEl.dataset.state = state;
  }
}

function setMissionMode(label) {
  setText(missionModeEl, label);
}

function updateSessionReadout() {
  setText(sessionPillEl, shortId(sessionId));
}

function updateMessageCount() {
  setText(messageCountEl, String(chatEl.childElementCount).padStart(2, '0'));
}

function updateLastSignal(label) {
  setText(lastSignalEl, `${label} ${timeStamp()}`);
}

function addMessage(role, text) {
  const article = document.createElement('article');
  article.className = `message ${role}`;

  const meta = document.createElement('div');
  meta.className = 'message__meta';

  const label = document.createElement('span');
  label.className = 'message__label';
  label.textContent = role === 'user' ? 'Operator' : 'Assistant';

  const time = document.createElement('span');
  time.className = 'message__time';
  time.textContent = timeStamp();

  const body = document.createElement('div');
  body.className = 'message__body';
  body.textContent = text;

  meta.append(label, time);
  article.append(meta, body);
  chatEl.appendChild(article);
  chatEl.scrollTop = chatEl.scrollHeight;

  updateMessageCount();
}

async function sendMessage(message) {
  const payload = { message };
  if (sessionId) {
    payload.sessionId = sessionId;
  }

  const response = await fetch('/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload)
  });

  if (!response.ok) {
    const error = await response.json().catch(() => ({}));
    throw new Error(error.error || 'Request failed.');
  }

  const data = await response.json();
  if (data.sessionId && data.sessionId !== sessionId) {
    sessionId = data.sessionId;
    localStorage.setItem(sessionKey, sessionId);
    updateSessionReadout();
  }

  return data.reply || '';
}

quickActionEls.forEach((button) => {
  button.addEventListener('click', () => {
    input.value = button.dataset.prompt || '';
    input.focus();
  });
});

updateSessionReadout();
setConnectionState(sessionId ? 'READY' : 'STANDBY', sessionId ? 'live' : 'idle');
setMissionMode('CONVERSATIONAL NAV');
updateMessageCount();

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  const message = input.value.trim();
  if (!message) return;

  addMessage('user', message);
  input.value = '';
  input.disabled = true;
  submitButton.disabled = true;
  setConnectionState('TRANSMITTING', 'pending');
  setMissionMode('COMMAND DISPATCH');
  updateLastSignal('Command sent');

  try {
    const reply = await sendMessage(message);
    addMessage('assistant', reply || '(No response)');
    setConnectionState('READY', 'live');
    setMissionMode('CONVERSATIONAL NAV');
    updateLastSignal('Reply received');
  } catch (error) {
    addMessage('assistant', `Error: ${error.message}`);
    setConnectionState('FAULT', 'error');
    setMissionMode('ATTENTION REQUIRED');
  } finally {
    input.disabled = false;
    submitButton.disabled = false;
    input.focus();
  }
});
