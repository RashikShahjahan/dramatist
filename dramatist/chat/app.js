import {draw} from './art.js';

const $ = selector => document.querySelector(selector);
const names = {base: 'Base', sft: 'SFT', rl: 'RL'};
const captions = {base: 'Pretrained model', sft: 'Supervised fine-tuning', rl: 'Reinforcement learning'};
const keys = Object.keys(names);
const icon = id => `<svg aria-hidden="true"><use href="#${id}"/></svg>`;
const prompt = $('#prompt');
const panels = $('#panels');
const options = $('#options');
const archive = $('#archive');
const form = $('#options form');
const chats = $('#chats');
const submit = $('#submit');
const recipients = document.querySelectorAll('#recipients button');
const status = $('#status');
const narrow = matchMedia('(max-width: 720px)');
const columns = {};
let settings = {temperature: 0.7, presence_penalty: 1.5, max_tokens: 256};
let active = 'base', focused = false, controller, storageKey, history = [];
let chat = {turns: []};
let target = 'all';

function notice(text = '') {
  $('#notice').textContent = text;
  $('#notice').hidden = !text;
}

function select(name, focus) {
  active = name;
  focused = focus && !narrow.matches;
  panels.classList.toggle('focus', focused);
  for (const key of keys) {
    const col = columns[key];
    col.hidden = focused && key !== active;
    col.classList.toggle('selected', key === active);
    const tab = $('nav .' + key);
    tab.classList.toggle('selected', key === active);
    tab.setAttribute('aria-pressed', key === active);
    const expand = col.querySelector('button');
    expand.innerHTML = icon(focused ? 'shrink' : 'expand');
    expand.title = focused ? 'Show all models' : 'Expand ' + names[key];
    if (!col.hidden) scrollEnd(key);
  }
}

function choose(value) {
  target = value;
  for (const button of recipients) {
    button.setAttribute('aria-pressed', button.value === target);
  }
  for (const key of keys) columns[key].classList.toggle('recipient', key === target);
  const label = target === 'all' ? 'Message all three models' : 'Message ' + names[target] + ' only';
  prompt.placeholder = label + '…';
  prompt.setAttribute('aria-label', label);
  if (target === 'all' && focused) select(active, false);
  if (target !== 'all' && (focused || narrow.matches)) select(target, focused);
  update();
}

for (const button of recipients) {
  button.onclick = () => {
    choose(button.value);
    prompt.focus();
  };
}

function build(labels) {
  for (const key of keys) {
    const col = columns[key] = document.createElement('article');
    col.className = key;
    col.innerHTML = `
      <div class="model">
        <div class="badge">${icon(key)}</div>
        <div class="details"><h3>${names[key]}</h3><div></div></div>
        <button></button>
      </div>
      <div class="empty"><canvas aria-hidden="true"></canvas><span>${captions[key]}</span></div>
      <div class="messages" hidden></div>`;
    col.querySelector('.details div').textContent = labels[key];
    col.querySelector('button').onclick = () => select(key, !focused);
    panels.append(col);
    draw(col.querySelector('canvas'), key);
    const tab = document.createElement('button');
    tab.className = key;
    tab.innerHTML = icon(key) + names[key];
    tab.onclick = () => select(key, false);
    $('nav').append(tab);
  }
  select('base', false);
  narrow.onchange = () => select(active, false);
}

function messages(key) {
  return columns[key].querySelector('.messages');
}

function scrollEnd(key) {
  const area = messages(key);
  area.scrollTop = area.scrollHeight;
}

function renderReply(key, reply) {
  const area = messages(key);
  const pinned = area.scrollHeight - area.scrollTop - area.clientHeight < 60;
  const turn = area.lastElementChild;
  const answer = turn.querySelector('.answer');
  answer.textContent = reply.text;
  answer.classList.toggle('pending', !reply.finish);
  if (reply.finish) {
    const meta = turn.querySelector('.meta');
    if (!reply.text.trim()) answer.textContent = 'No text returned.';
    const suffix = {length: ' · Token limit', stopped: ' · Stopped'}[reply.finish] || '';
    meta.textContent = reply.tokens + (reply.tokens === 1 ? ' token' : ' tokens') + suffix;
    if (reply.text.trim()) {
      const copy = document.createElement('button');
      copy.title = 'Copy response';
      copy.innerHTML = icon('copy');
      copy.onclick = async () => {
        try {
          await navigator.clipboard.writeText(reply.text);
          copy.innerHTML = icon('check');
          setTimeout(() => copy.innerHTML = icon('copy'), 1500);
        } catch {
          notice('Clipboard unavailable. Select the reply to copy it.');
        }
      };
      meta.append(copy);
    }
  }
  if (pinned) scrollEnd(key);
}

function appendTurn(turn) {
  for (const key of Object.keys(turn.replies)) {
    const area = messages(key);
    columns[key].querySelector('.empty').hidden = true;
    area.hidden = false;
    const block = document.createElement('div');
    block.className = 'turn';
    block.innerHTML = `<div class="user"></div><div class="author">${icon(key)}${names[key]}</div>
      <div class="answer"></div><div class="meta"></div>`;
    block.querySelector('.user').textContent = turn.prompt;
    if (turn.target && turn.target !== 'all') {
      const label = document.createElement('small');
      label.className = 'direct';
      label.textContent = 'To ' + names[key] + ' only';
      block.prepend(label);
    }
    area.append(block);
    renderReply(key, turn.replies[key]);
    scrollEnd(key);
  }
}

function showChat(value) {
  chat = value;
  for (const key of keys) {
    messages(key).replaceChildren();
    messages(key).hidden = true;
    columns[key].querySelector('.empty').hidden = false;
  }
  chat.turns.forEach(appendTurn);
  notice();
  update();
}

function persist() {
  try {
    localStorage.setItem(storageKey, JSON.stringify(history));
  } catch {
    notice('Browser storage unavailable or full. Changes will only last in this tab.');
  }
}

$('#past').onclick = () => {
  chats.textContent = history.length ? '' : 'No conversations yet.';
  for (const item of history) {
    const row = document.createElement('div');
    row.className = 'saved';
    row.innerHTML = `<button><span></span><small></small></button>
      <button title="Delete conversation">${icon('trash')}</button>`;
    row.querySelector('span').textContent = item.turns[0].prompt;
    row.querySelector('small').textContent = new Date(item.time).toLocaleString();
    row.firstElementChild.onclick = () => {
      archive.close();
      showChat(item);
      choose(item.turns.at(-1).target ?? 'all');
    };
    row.lastElementChild.onclick = () => {
      if (!confirm('Delete this conversation from this browser?')) return;
      history = history.filter(other => other !== item);
      if (chat === item) {
        showChat({turns: []});
        choose('all');
      }
      persist();
      row.remove();
      if (!history.length) chats.textContent = 'No conversations yet.';
    };
    chats.append(row);
  }
  archive.showModal();
};

$('#new').onclick = () => {
  prompt.value = '';
  showChat({turns: []});
  choose('all');
  select('base', false);
  prompt.focus();
};

$('#settings').onclick = () => {
  for (const [name, value] of Object.entries(settings)) form.elements[name].value = value;
  options.showModal();
};
form.onsubmit = () => {
  for (const name of Object.keys(settings)) settings[name] = form.elements[name].valueAsNumber;
  update();
};
for (const dialog of [options, archive]) {
  dialog.querySelector('h2 button').onclick = () => dialog.close();
}

function update() {
  const busy = Boolean(controller);
  $('#new').disabled = $('#past').disabled = busy || !storageKey;
  $('#settings').disabled = busy;
  for (const button of recipients) button.disabled = busy || !storageKey;
  $('#suggestions').hidden = busy || chat.turns.length > 0;
  $('#retry').hidden = !busy && !chat.turns.length;
  $('#retry').disabled = busy;
  const last = chat.turns.at(-1)?.target ?? 'all';
  $('#retry span').textContent = 'Regenerate ' + (last === 'all' ? 'all' : names[last]);
  $('#summary').textContent = `Temp ${settings.temperature}  ·  ${settings.max_tokens} tokens`;
  submit.disabled = !busy && (!storageKey || !prompt.value.trim());
  const destination = target === 'all' ? 'all three models' : names[target] + ' only';
  submit.setAttribute('aria-label', busy ? 'Stop generating' : 'Send to ' + destination);
  submit.innerHTML = icon(busy ? 'stop' : 'send');
  prompt.style.height = 'auto';
  prompt.style.height = prompt.scrollHeight + 'px';
}

async function stream(payload, signal, apply) {
  const response = await fetch('/chat', {
    method: 'POST', signal,
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(payload),
  });
  if (!response.ok) throw new Error(await response.text());
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let pending = '';
  while (true) {
    const {done, value} = await reader.read();
    if (done) break;
    const lines = (pending + value).split('\n');
    pending = lines.pop();
    for (const line of lines) {
      const data = JSON.parse(line);
      if (data.error) throw new Error(data.error);
      apply(data);
    }
  }
}

async function send(text, retry = false) {
  if (controller || !text || !storageKey) return;
  controller = new AbortController();
  const previous = retry ? chat.turns.slice(0, -1) : chat.turns;
  const recipient = retry ? (chat.turns.at(-1).target ?? 'all') : target;
  const selected = recipient === 'all' ? keys : [recipient];
  if (recipient !== 'all' && active !== recipient && (focused || narrow.matches)) {
    select(recipient, focused);
  }
  if (retry) {
    for (const key of selected) messages(key).lastElementChild.remove();
  } else {
    prompt.value = '';
  }
  notice();
  update();
  const replies = Object.fromEntries(selected.map(key => [key, {text: '', tokens: 0}]));
  const turn = {prompt: text, target: recipient, replies};
  appendTurn(turn);
  const turns = previous.map(t => ({
    prompt: t.prompt,
    target: t.target,
    replies: Object.fromEntries(Object.entries(t.replies).map(([key, reply]) => [key, reply.text])),
  }));
  try {
    await stream({...settings, target: recipient, prompt: text, turns}, controller.signal, data => {
      for (const [key, reply] of Object.entries(data)) {
        replies[key] = reply;
        renderReply(key, reply);
      }
    });
    if (selected.some(key => !replies[key].finish)) throw new Error('The connection was interrupted.');
  } catch (err) {
    if (!controller.signal.aborted) {
      showChat(chat);
      if (!retry && !prompt.value) prompt.value = text;
      notice(err.message || 'Could not reach the local server.');
      return;
    }
    for (const key of selected) {
      if (replies[key].finish) continue;
      replies[key].finish = 'stopped';
      renderReply(key, replies[key]);
    }
  } finally {
    controller = null;
    if (selected.every(key => replies[key].finish)) {
      chat.turns = [...previous, turn];
      chat.time = Date.now();
      history = [chat, ...history.filter(other => other !== chat)];
      persist();
    }
    update();
  }
}

prompt.oninput = update;
prompt.onkeydown = event => {
  if (event.key === 'Enter' && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    if (!controller) send(prompt.value.trim());
  }
};
$('#composer').onsubmit = event => {
  event.preventDefault();
  if (controller) controller.abort();
  else send(prompt.value.trim());
};
$('#retry').onclick = () => send(chat.turns.at(-1).prompt, true);
for (const suggestion of document.querySelectorAll('#suggestions button')) {
  suggestion.onclick = () => send(suggestion.textContent);
}

async function init() {
  update();
  try {
    const response = await fetch('/models');
    if (!response.ok) throw new Error();
    const labels = await response.json();
    build(labels);
    storageKey = 'dramatist-v1:' + JSON.stringify(labels);
    status.textContent = 'Local MLX';
    status.className = 'online';
    try {
      history = JSON.parse(localStorage.getItem(storageKey)) || [];
    } catch {
      notice('Could not read chat history in this browser.');
    }
    update();
  } catch {
    status.textContent = 'Offline';
    notice('Unable to load models. Check the local server and reload.');
  }
}
init();
