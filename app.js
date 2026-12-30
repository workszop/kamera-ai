import { LABELS } from './labels.js';
import { T } from './i18n.js';
import { icon } from './icons.js';
import { TASKS, TONE, TASK_ICON, LIMBS, VALUES, showExercise, drawComparison } from './dataset.js';
import { showChat, redrawChat } from './chat.js';

const $ = id => document.getElementById(id);
const SAMPLE = { classify: 'classify.jpg', detect: 'detect.jpg', obb: 'orient.jpg', pose: 'pose.jpg', segment: 'segment.jpg' };

// Polish by default. ?lang=en in the address, or an earlier choice, changes it.
const remembered = () => { try { return localStorage.getItem('kamera-lang'); } catch { return null; } };
let lang = [new URLSearchParams(location.search).get('lang'), remembered()].find(l => T[l]) || 'pl';
const ui = () => T[lang].ui;
const decimal = text => (lang === 'pl' ? text.replace('.', ',') : text);

const PALETTE = ['#7A5AC2', '#177AA8', '#078342', '#C6478B', '#A85B00', '#44403C', '#4B55C4', '#00807A', '#8A3FA0', '#6B7A00'];
const color = n => PALETTE[n % PALETTE.length];
// Classes take colours in order of appearance, so the ones on screen differ for as long as possible
const inks = new Map();
const classColor = cls => color(inks.get(cls) ?? inks.set(cls, inks.size).get(cls));
const MAX_SIDE = 1280;

const state = {
  task: 'classify', backend: 'wasm',
  chat: false,       // the chat tab is open instead of a task
  own: null,         // the visitor's picture; stays when the task changes
  picture: null,     // canvas the current request was made from
  shown: null,       // canvas that belongs to `result`
  result: null, hidden: new Set(), stream: null,
};
const worker = new Worker(new URL('worker.js', import.meta.url), { type: 'module' });
const view = $('view'), ctx = view.getContext('2d');
let lastId = 0, busy = false, waiting = null, inFlight = null;

// ---------- talking to the worker: one request at a time, only the newest one waits ----------

const options = () => ({ conf: +$('conf').value, iou: +$('iou').value });

function request(type, picture) {
  // A slider moved while a picture waits: the picture will use the new slider values anyway
  if (type === 'post' && (waiting?.type === 'run')) return;
  waiting = { type, picture, task: state.task };
  if (!busy) next();
}

async function next() {
  const job = waiting;
  waiting = null;
  if (!job) return;
  busy = true;
  inFlight = { ...job, id: ++lastId };
  const message = { type: job.type, id: lastId, task: job.task, backend: state.backend, options: options() };
  if (job.type === 'run') {
    message.bitmap = await createImageBitmap(job.picture);
    worker.postMessage(message, [message.bitmap]);
  } else worker.postMessage(message);
}

worker.onmessage = ({ data }) => {
  if (data.type === 'progress' || data.type === 'preparing') {
    if (data.task !== state.task) return;
    if (data.type === 'preparing') return status(ui().preparing, 1);
    const mb = n => decimal((n / 1e6).toFixed(1));
    return status(ui().downloading(mb(data.loaded), data.total && mb(data.total)), data.total ? data.loaded / data.total : 0);
  }
  const job = inFlight;
  busy = false;
  if (data.type === 'error') failed(data, job);
  else if (job.task === state.task && !data.stale) {
    state.result = { ...data, timing: { ...state.result?.timing, ...data.timing } };
    if (job.type === 'run') state.shown = job.picture;
    status(null);
    render();
  }
  if (state.stream && !waiting) grabFrame();
  else next();
};
worker.onerror = e => { busy = false; status(null); showError(`${ui().errStart} ${e.message || ''}`); };

function failed(data, job) {
  if (data.backend === 'webgpu' && !data.http) {
    // Drivers differ: when the GPU refuses, carry on with the CPU
    state.backend = 'wasm';
    $('backend').value = 'wasm';
    showError(ui().errGpu);
    console.warn(data.message);
    if (!waiting && job.picture) waiting = { ...job, task: state.task };
    return;
  }
  status(null);
  stopCamera();
  showError(data.http ? ui().errDownload(data.http) : ui().errRun(data.message));
}

function status(text, part) {
  $('status').hidden = !text;
  if (!text) return;
  $('statusText').textContent = text;
  $('bar').style.width = `${(part || 0) * 100}%`;
}
function showError(text) {
  $('error').hidden = !text;
  $('error').textContent = text || '';
}

// ---------- pictures ----------

function toCanvas(source, width, height, mirror) {
  const scale = Math.min(1, MAX_SIDE / Math.max(width, height));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(1, Math.round(width * scale));
  canvas.height = Math.max(1, Math.round(height * scale));
  const c = canvas.getContext('2d');
  c.imageSmoothingQuality = 'high';
  if (mirror) c.setTransform(-1, 0, 0, 1, canvas.width, 0);
  c.drawImage(source, 0, 0, canvas.width, canvas.height);
  return canvas;
}

function setPicture(canvas) {
  state.picture = canvas;
  state.shown = canvas;
  state.result = null;
  status(ui().looking, 0);
  render();
  request('run', canvas);
}

async function openPicture(blob, own) {
  const task = state.task;
  try {
    const bitmap = await createImageBitmap(blob);
    const canvas = toCanvas(bitmap, bitmap.width, bitmap.height);
    bitmap.close();
    if (own) state.own = canvas;
    if (own || task === state.task) setPicture(canvas);
  } catch {
    status(null);
    showError(ui().errFile);
  }
}

async function openSample() {
  const task = state.task;
  state.own = null;
  try {
    const res = await fetch(`samples/${SAMPLE[task]}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    if (task === state.task && !state.own && !state.stream) await openPicture(blob, false);
  } catch (e) {
    status(null);
    showError(ui().errSample(e.message));
  }
}

function pickFile(file) {
  if (!file) return;
  showError();
  stopCamera();
  openPicture(file, true);
}

const video = Object.assign(document.createElement('video'), { muted: true, playsInline: true });

async function startCamera() {
  showError();
  if (!navigator.mediaDevices?.getUserMedia) return showError(ui().errSecure);
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    video.srcObject = state.stream;
    await video.play();
    $('cameraText').textContent = ui().stopCamera;
    if (!busy) grabFrame();
  } catch (e) {
    stopCamera();
    showError(e.name === 'NotAllowedError' ? ui().errBlocked : ui().errCamera(e.message));
  }
}

function stopCamera() {
  if (!state.stream) return;
  for (const track of state.stream.getTracks()) track.stop();
  state.stream = null;
  $('cameraText').textContent = ui().camera;
  if (state.picture) state.own = state.picture; // the last frame stays as a picture to explore
}

function grabFrame() {
  if (!state.stream) return;
  if (!video.videoWidth) return void setTimeout(() => { if (!busy) grabFrame(); }, 100);
  const facing = state.stream.getVideoTracks()[0].getSettings().facingMode;
  state.picture = toCanvas(video, video.videoWidth, video.videoHeight, facing !== 'environment');
  request('run', state.picture);
}

// ---------- drawing ----------

const visible = d => !state.hidden.has(d.cls);

function render() {
  const { shown, result, task } = state;
  if (shown) {
    if (view.width !== shown.width || view.height !== shown.height) { view.width = shown.width; view.height = shown.height; }
    ctx.drawImage(shown, 0, 0);
    if (task === 'classify') drawCrop();
    else if (result) drawObjects(result);
  }
  renderResults();
  renderTimes();
  renderSteps();
}

function path(points) {
  ctx.beginPath();
  points.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y)));
  ctx.closePath();
}
const outline = d => path(d.poly || [[d.box[0], d.box[1]], [d.box[2], d.box[1]], [d.box[2], d.box[3]], [d.box[0], d.box[3]]]);

function drawObjects({ dets, candidates }) {
  const { task } = state, unit = Math.max(view.width, view.height) / 1000;
  // One colour per object where objects must be told apart, one per class elsewhere
  const paint = (d, i) => (task === 'segment' || task === 'pose' ? color(i) : classColor(d.cls));
  ctx.lineJoin = ctx.lineCap = 'round';

  if ($('raw').checked) {
    ctx.lineWidth = Math.max(1, unit);
    ctx.globalAlpha = 0.6;
    for (const c of candidates) if (visible(c)) { ctx.strokeStyle = '#fff'; outline(c); ctx.stroke(); }
    ctx.globalAlpha = 1;
  }
  const list = dets.map((d, i) => ({ d, ink: paint(d, i) })).filter(o => visible(o.d));
  if (task === 'segment') drawMasks(list);
  for (const { d, ink } of list) {
    outline(d);
    ctx.strokeStyle = 'rgba(0,0,0,.45)'; ctx.lineWidth = 4 * unit; ctx.stroke();
    ctx.strokeStyle = ink; ctx.lineWidth = (task === 'pose' ? 1.5 : 2.5) * unit; ctx.stroke();
  }
  if (task === 'pose') for (const { d, ink } of list) drawPose(d, ink, unit);

  // Best results last, so their labels end up on top. In a crowd, small boxes go without.
  const zoom = view.width / (view.clientWidth || view.width); // keeps labels readable on small screens
  const size = Math.max(15 * unit, 14 * zoom), names = LABELS[lang][task];
  ctx.font = `600 ${size}px "IBM Plex Sans", sans-serif`;
  ctx.textBaseline = 'middle';
  for (const { d, ink } of [...list].reverse()) {
    const [x, y, wide] = d.poly
      ? [Math.min(...d.poly.map(p => p[0])), Math.min(...d.poly.map(p => p[1])), Math.max(...d.poly.map(p => p[0])) - Math.min(...d.poly.map(p => p[0]))]
      : [d.box[0], d.box[1], d.box[2] - d.box[0]];
    if (list.length > 12 && wide < 3 * size) continue;
    const text = `${names[d.cls]} ${Math.round(d.score * 100)}%`, w = ctx.measureText(text).width + size * 0.8, h = size * 1.5;
    const tx = Math.max(0, Math.min(x, view.width - w)), ty = y >= h ? y - h : y;
    ctx.fillStyle = ink; ctx.fillRect(tx, ty, w, h);
    ctx.fillStyle = 'rgba(0,0,0,.3)'; ctx.fillRect(tx, ty, w, h);
    ctx.fillStyle = '#fff'; ctx.fillText(text, tx + size * 0.4, ty + h / 2);
  }
}

function drawMasks(list) {
  for (const { d: { mask }, ink } of [...list].reverse()) {
    if (!mask.w || !mask.h) continue;
    const layer = new OffscreenCanvas(mask.w, mask.h), c = layer.getContext('2d');
    const image = c.createImageData(mask.w, mask.h);
    const [r, g, b] = [1, 3, 5].map(i => parseInt(ink.slice(i, i + 2), 16));
    for (let i = 0, p = 0; i < mask.data.length; i++, p += 4) {
      if (mask.data[i]) { image.data[p] = r; image.data[p + 1] = g; image.data[p + 2] = b; image.data[p + 3] = 150; }
    }
    c.putImageData(image, 0, 0);
    ctx.drawImage(layer, mask.x, mask.y);
  }
}

function drawPose(d, ink, unit) {
  const seen = p => p[2] > 0.5, k = d.keypoints;
  const thick = Math.max(2, Math.min(5 * unit, (d.box[3] - d.box[1]) / 45));
  for (const [style, extra] of [['rgba(0,0,0,.5)', 2 * unit], [ink, 0]]) {
    ctx.strokeStyle = style; ctx.lineWidth = thick + extra;
    for (const [a, b] of LIMBS) {
      if (!seen(k[a]) || !seen(k[b])) continue;
      ctx.beginPath(); ctx.moveTo(k[a][0], k[a][1]); ctx.lineTo(k[b][0], k[b][1]); ctx.stroke();
    }
  }
  for (const p of k) if (seen(p)) {
    ctx.beginPath(); ctx.arc(p[0], p[1], thick, 0, 7);
    ctx.fillStyle = '#fff'; ctx.fill();
    ctx.strokeStyle = ink; ctx.lineWidth = thick / 2; ctx.stroke();
  }
}

function drawCrop() {
  const side = Math.min(view.width, view.height) * 224 / 256, x = (view.width - side) / 2, y = (view.height - side) / 2;
  ctx.fillStyle = 'rgba(255,255,255,.6)';
  ctx.beginPath(); ctx.rect(0, 0, view.width, view.height); ctx.rect(x, y, side, side); ctx.fill('evenodd');
  ctx.strokeStyle = '#1C1917'; ctx.lineWidth = Math.max(2, view.width / 500); ctx.strokeRect(x, y, side, side);
}

// ---------- side panel ----------

const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

function renderResults() {
  const { result, task } = state, box = $('results'), names = LABELS[lang][task];
  $('resultTitle').textContent = task === 'classify' ? ui().best : ui().found;
  if (!result) return box.replaceChildren(el('p', { className: 'note', textContent: ui().waiting }));
  if (task === 'classify') {
    return box.replaceChildren(...result.dets.map(d => {
      const fill = el('i');
      fill.style.width = `${d.score * 100}%`;
      return el('div', { className: 'guess' }, el('span', {}, names[d.cls], ...(lang === 'pl' && names[d.cls] !== LABELS.en.classify[d.cls] ? [el('small', { textContent: LABELS.en.classify[d.cls], lang: 'en' })] : [])), el('b', { textContent: decimal(`${(d.score * 100).toFixed(1)}%`) }), el('div', {}, fill));
    }));
  }
  const counts = new Map();
  for (const d of result.dets) counts.set(d.cls, (counts.get(d.cls) || 0) + 1);
  for (const cls of state.hidden) if (!counts.has(cls)) counts.set(cls, 0);
  if (!counts.size) return box.replaceChildren(el('p', { className: 'note', textContent: ui().nothing }));
  const focused = document.activeElement?.dataset?.cls;
  const chips = [...counts].sort((a, b) => b[1] - a[1]).map(([cls, n]) => {
    const dot = el('i');
    dot.style.background = task === 'segment' || task === 'pose' ? '#857C69' : classColor(cls);
    const chip = el('button', { className: 'chip', type: 'button', title: ui().toggle }, dot, `${names[cls]} `, el('b', { textContent: n }));
    chip.dataset.cls = cls;
    chip.setAttribute('aria-pressed', String(!state.hidden.has(cls)));
    chip.onclick = () => { state.hidden.has(cls) ? state.hidden.delete(cls) : state.hidden.add(cls); render(); };
    return chip;
  });
  box.replaceChildren(el('div', { className: 'chips' }, ...chips));
  if (focused) chips.find(c => c.dataset.cls === focused)?.focus();
}

function renderTimes() {
  const t = state.result?.timing, ms = v => (v == null ? '–' : `${v < 10 ? decimal(v.toFixed(1)) : Math.round(v)} ms`);
  const values = [t?.pre, t?.infer, t?.post, t && t.pre + t.infer + t.post];
  $('total').textContent = ms(values[3]);
  $('times').replaceChildren(...ui().rows.map((name, i) => el('div', {}, el('dt', { textContent: name }), el('dd', { textContent: ms(values[i]) }))));
}

const card = (title, ...body) => el('div', { className: 'card' }, el('div', { className: 'card-head' }, el('h3', { textContent: title })), el('div', { className: 'card-body' }, ...body));

function renderSteps() {
  $('steps').replaceChildren(...T[lang].tasks[state.task].steps(state.result).map(([title, text, code]) => {
    const li = el('li', { className: 'card' });
    li.append(...card(title, el('p', { textContent: text }), el('code', { textContent: code })).childNodes);
    return li;
  }));
}

// ---------- texts around the model ----------

/** Everything that depends on the task or the language, but not on the model's result */
function renderTask() {
  const { task } = state, info = T[lang].tasks[task], tone = TONE[task];
  for (const tab of $('tabs').children) {
    const on = tab.dataset.task === (state.chat ? 'chat' : task);
    tab.textContent = T[lang].tasks[tab.dataset.task]?.name || ui().chatLink;
    tab.setAttribute('aria-selected', String(on));
    tab.tabIndex = on ? 0 : -1;
    if (on && !state.chat) $('panel').setAttribute('aria-labelledby', tab.id);
  }
  for (const id of ['panel', 'compare', 'how', 'scores']) $(id).hidden = state.chat;
  $('chat').hidden = !state.chat;
  $('dataBadge').className = `badge badge-lg tone-${tone}`;
  $('dataBadge').innerHTML = icon(TASK_ICON[task]);
  $('exStage').dataset.tone = $('exRecord').dataset.tone = tone;
  $('exTitle').textContent = info.title;
  $('exTry').textContent = info.try;
  $('facts').replaceChildren(...info.facts.map(([n, text]) => el('div', { className: `fact edu-block tone-${tone}` }, el('b', { textContent: n }), el('span', { textContent: text }))));
  [$('factSource').textContent, $('factSource').href] = info.src;
  $('hard').replaceChildren(...info.hard.map(([title, text]) => {
    const c = card(title, el('p', { textContent: text })), badge = el('span', { className: `badge tone-${tone}` }), head = c.firstChild;
    badge.innerHTML = icon('triangle-alert');
    head.replaceChildren(el('span', { className: 'tile-h' }, badge, head.firstChild));
    return c;
  }));
  $('controls').hidden = task === 'classify';
  showExercise(task, T[lang], lang);
}

function renderComparison() {
  const most = Math.max(...Object.values(VALUES)), { value, values, labeller, correct } = ui();
  $('compareCards').replaceChildren(...TASKS.map(task => {
    const info = T[lang].tasks[task], canvas = el('canvas');
    canvas.setAttribute('role', 'img');
    canvas.setAttribute('aria-label', `${info.name}: ${info.human}`);
    drawComparison(canvas, task, LABELS[lang].pose[0]);
    const c = card(info.name, canvas, el('p', {}, el('b', { textContent: labeller }), info.human), el('p', {}, el('b', { textContent: correct }), info.right));
    c.classList.add('stage');
    c.dataset.tone = TONE[task];
    return c;
  }));
  $('compareBars').replaceChildren(el('div', { className: 'card-body' }, ...TASKS.map(task => {
    const bar = el('i', { className: `tone-${TONE[task]}` });
    bar.style.width = `${VALUES[task] / most * 100}%`;
    return el('div', { className: 'vbar' }, el('b', { textContent: T[lang].tasks[task].name }), el('span', {}, bar), el('span', { textContent: `${VALUES[task]} ${VALUES[task] === 1 ? value : values}` }));
  })));
}

function setLang(next) {
  lang = next;
  const texts = ui();
  document.documentElement.lang = lang;
  document.title = texts.docTitle;
  document.querySelector('meta[name=description]').content = texts.docDesc;
  for (const node of document.querySelectorAll('[data-t]')) node.textContent = texts[node.dataset.t];
  for (const node of document.querySelectorAll('[data-label]')) node.setAttribute('aria-label', texts[node.dataset.label]);
  for (const node of document.querySelectorAll('[data-tip]')) node.title = texts[node.dataset.tip];
  for (const b of $('lang').children) {
    b.classList.toggle('active', b.dataset.lang === lang);
    b.setAttribute('aria-pressed', String(b.dataset.lang === lang));
  }
  $('cameraText').textContent = state.stream ? texts.stopCamera : texts.camera;
  $('foot').innerHTML = texts.foot;
  const row = (tag, cells) => el('tr', {}, ...cells.map((text, i) => el(tag, { textContent: text, className: i > 2 ? 'num' : '' })));
  $('scoreTable').replaceChildren(el('thead', {}, row('th', texts.th)), el('tbody', {}, ...texts.scores.map(cells => row('td', cells))));
  showError();
  if (!$('status').hidden) $('statusText').textContent = texts.loading;
  showSliders();
  renderComparison();
  showChat(T[lang], LABELS[lang].detect, lang);
  renderTask();
  render();
}

// ---------- controls ----------

function openTab(name) {
  if (name !== 'chat') return setTask(name);
  stopCamera();
  state.chat = true;
  history.replaceState(null, '', '#chat');
  renderTask();
  redrawChat();
}

function setTask(task) {
  state.chat = false;
  state.task = task;
  state.result = null;
  state.hidden.clear();
  inks.clear();
  history.replaceState(null, '', `#${task}`);
  renderTask();
  showError();
  status(ui().loading, 0);
  if (state.stream) { render(); if (!busy) grabFrame(); }
  else if (state.own) setPicture(state.own);
  else { render(); openSample(); }
}

for (const task of [...TASKS, 'chat']) {
  const tab = el('button', { id: `tab-${task}`, type: 'button' });
  tab.dataset.task = task;
  tab.setAttribute('role', 'tab');
  tab.setAttribute('aria-controls', task === 'chat' ? 'chat' : 'panel');
  tab.onclick = () => task !== (state.chat ? 'chat' : state.task) && openTab(task);
  $('tabs').append(tab);
}
for (const b of $('lang').children) {
  b.onclick = () => { try { localStorage.setItem('kamera-lang', b.dataset.lang); } catch { /* private mode */ } setLang(b.dataset.lang); };
}
for (const node of document.querySelectorAll('[data-icon]')) node.innerHTML = icon(node.dataset.icon);

// Arrows appear only while the row of tasks does not fit
{
  const track = $('tabs'), [prev, next] = $('nav').querySelectorAll('.edu-nav-arrow');
  const sync = () => {
    const over = track.scrollWidth > track.clientWidth + 1;
    prev.hidden = !over || track.scrollLeft <= 0;
    next.hidden = !over || track.scrollLeft + track.clientWidth >= track.scrollWidth - 1;
  };
  for (const b of [prev, next]) b.onclick = () => track.scrollBy({ left: b.dataset.dir * track.clientWidth * 0.8, behavior: 'smooth' });
  track.addEventListener('scroll', sync, { passive: true });
  new ResizeObserver(sync).observe(track);
}
$('tabs').onkeydown = e => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (!step) return;
  const tabs = [...$('tabs').children], to = tabs[(tabs.findIndex(t => t.getAttribute('aria-selected') === 'true') + step + tabs.length) % tabs.length];
  openTab(to.dataset.task);
  to.focus();
};

function showSliders() {
  $('confOut').textContent = `${Math.round($('conf').value * 100)}%`;
  $('iouOut').textContent = decimal((+$('iou').value).toFixed(2));
}
for (const id of ['conf', 'iou']) $(id).oninput = () => { showSliders(); if (state.result && !state.stream) request('post'); };
$('raw').onchange = render;
$('backend').onchange = () => {
  state.backend = $('backend').value;
  showError();
  if (state.picture && !state.stream) { status(ui().loading, 0); request('run', state.picture); }
};
$('upload').onclick = () => $('file').click();
$('file').onchange = () => { pickFile($('file').files[0]); $('file').value = ''; };
$('sample').onclick = () => { stopCamera(); state.own = null; showError(); openSample(); };
$('camera').onclick = () => (state.stream ? stopCamera() : startCamera());

const stage = $('stage');
addEventListener('dragover', e => { e.preventDefault(); stage.classList.add('over'); });
addEventListener('dragleave', e => { if (!e.relatedTarget) stage.classList.remove('over'); });
addEventListener('drop', e => { e.preventDefault(); stage.classList.remove('over'); pickFile(e.dataTransfer.files[0]); });
addEventListener('paste', e => pickFile([...e.clipboardData.files].find(f => f.type.startsWith('image/'))));

// Use the GPU only if there is a real one. A software-emulated GPU is far slower than the CPU path.
async function chooseBackend() {
  const adapter = await navigator.gpu?.requestAdapter().catch(() => null);
  const emulated = adapter?.info?.isFallbackAdapter || adapter?.isFallbackAdapter || /swiftshader|llvmpipe/i.test(`${adapter?.info?.architecture} ${adapter?.info?.description}`);
  if (adapter && !emulated) state.backend = 'webgpu';
  $('backend').options[0].disabled = !adapter;
  $('backend').value = state.backend;
}

const hash = location.hash.slice(1);
if (TASKS.includes(hash)) state.task = hash;
setLang(lang);
await chooseBackend();
openTab(hash === 'chat' ? 'chat' : state.task);

// Show the page once the fonts are there, then redraw what is painted on canvas
const FONTS = ['400 1em Outfit', '700 1em Outfit', '400 1em "IBM Plex Sans"', '600 1em "IBM Plex Sans"', '400 1em "Roboto Mono"'];
Promise.race([
  Promise.all(FONTS.map(f => document.fonts.load(f).catch(() => null))),
  new Promise(done => setTimeout(done, 1500)),
]).then(() => { document.documentElement.classList.add('app-ready'); renderComparison(); redrawChat(); render(); });
