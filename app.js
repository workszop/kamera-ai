import { LABELS } from './labels.js';

const $ = id => document.getElementById(id);
const fmt = n => n.toLocaleString('en');
const shape = d => (d ? d.join(' × ') : '…');

// What the page says about each task. `steps` may use the shapes and counts of the latest run.
const INFO = {
  detect: {
    name: 'Detect', sample: 'detect.jpg',
    title: 'Detection: what is there, and where?',
    lead: 'The oldest question a YOLO answers. For every object it returns a class and an upright box.',
    try: 'Tick “Show the boxes before duplicates are removed”, then drag the overlap slider to 0.95. The extra boxes stay, and you see why this clean-up step exists.',
    steps: r => [
      ['Fit the picture', 'It is scaled to 640 pixels and padded with grey, so its proportions stay the same.', '3 × 640 × 640'],
      ['One look, many guesses', 'Three grids (80 × 80, 40 × 40 and 20 × 20 cells) cover small, medium and large objects. Each cell suggests one box and 80 class scores.', `boxes ${shape(r?.dims.boxes)} · scores ${shape(r?.dims.scores)}`],
      ['Keep the confident ones', 'Guesses below the confidence slider are dropped.', r ? `${fmt(r.cells)} cells → ${fmt(r.candidateCount)} guesses` : '…'],
      ['Remove duplicates', 'Neighbouring cells often see the same object. Non-maximum suppression keeps the best box of each group.', r ? `${fmt(r.candidateCount)} → ${fmt(r.dets.length)} objects` : '…'],
    ],
  },
  segment: {
    name: 'Segment', sample: 'segment.jpg',
    title: 'Segmentation: which pixels belong to it?',
    lead: 'Detection plus an outline. Each object gets its own mask, even when two of the same kind touch.',
    try: 'Look at where two animals overlap: each keeps its own colour. That is instance segmentation. Semantic segmentation would paint them all alike.',
    steps: r => [
      ['Detect first', 'The same grids suggest boxes and classes, as in detection.', `boxes ${shape(r?.dims.boxes)}`],
      ['Draw 32 shared sketches', 'Once per picture, the network draws 32 small grey pictures called prototypes.', `prototypes ${shape(r?.dims.prototypes)}`],
      ['Mix them', 'Each object has 32 numbers: how much of every sketch to add or subtract. The sum is its mask, so a mask costs almost nothing extra.', `coefficients ${shape(r?.dims.mask_coefficients)}`],
      ['Judge the mask', 'A separate output predicts how good the mask is. It is blended with the class score.', r ? `${fmt(r.candidateCount)} guesses → ${fmt(r.dets.length)} masks` : '…'],
    ],
  },
  pose: {
    name: 'Pose', sample: 'pose.jpg',
    title: 'Pose: how is the body placed?',
    lead: 'For each person the model finds 17 points: nose, eyes, ears, shoulders, elbows, wrists, hips, knees and ankles.',
    try: 'Open your camera and hide one hand behind your back. Every point has its own visibility score, and points below 0.5 are not drawn.',
    steps: r => [
      ['Find people', 'Only one class is known here, person, and only the two coarser grids are used.', '3 × 640 × 640'],
      ['Keep the best 300', 'Placing the points takes more work, so it is done only for the 300 most promising places.', `boxes ${shape(r?.dims.boxes)}`],
      ['Place 17 points', 'Every point has a position across, a position down and a visibility score.', `keypoints ${shape(r?.dims.keypoints)}`],
      ['Judge the pose', 'The final score rests mostly on how good the pose looks, and less on “this is a person”.', r ? `${fmt(r.candidateCount)} guesses → ${fmt(r.dets.length)} people` : '…'],
    ],
  },
  obb: {
    name: 'Oriented boxes', sample: 'orient.jpg',
    title: 'Oriented boxes: which way does it point?',
    lead: 'From above, things point in every direction. An upright box around a slanted plane is mostly tarmac, so this model adds an angle.',
    try: 'Use it on aerial or satellite pictures. It has never been trained on photos taken from the ground, so expect odd answers there.',
    steps: r => [
      ['Use a bigger picture', 'Objects in aerial photos are tiny, so the input grows to 1024 pixels. That is 2.56 times the pixels of the other tasks.', '3 × 1024 × 1024'],
      ['Predict five numbers', 'Centre across, centre down, width, height and angle.', `boxes ${shape(r?.dims.boxes)}`],
      ['Score 15 classes', 'Planes, ships, vehicles, harbours, sports fields and so on, from the DOTA dataset.', `scores ${shape(r?.dims.scores)}`],
      ['Compare turned boxes', 'Duplicates are removed as before, but the overlap of two turned rectangles has to be cut out as a polygon.', r ? `${fmt(r.candidateCount)} guesses → ${fmt(r.dets.length)} objects` : '…'],
    ],
  },
  classify: {
    name: 'Classify', sample: 'classify.jpg',
    title: 'Classification: what is this a picture of?',
    lead: 'One answer for the whole picture, with no location. It is the smallest and fastest of the five.',
    try: 'Give it something outside its 1,000 classes, such as a person. It still has to answer, because the percentages always add up to 100.',
    steps: r => [
      ['Crop the middle', 'The short side becomes 256 pixels and the central 224 × 224 are kept. The bright square shows what the model sees.', '3 × 224 × 224'],
      ['Shrink to a summary', 'The backbone, the same kind the other four tasks build on, turns the picture into one list of numbers. No grid and no boxes are needed.', '2.9 M parameters'],
      ['Score 1,000 classes', 'Each ImageNet class gets a raw score, which can be any number.', `output ${shape(r?.dims.output)}`],
      ['Turn scores into percentages', 'Softmax makes them positive and lets them add up to 100%.', r ? `best guess ${(r.dets[0].score * 100).toFixed(1)}%` : '…'],
    ],
  },
};

const PALETTE = ['#2f8f7b', '#c8663a', '#4a74b8', '#b8912a', '#8a5aa8', '#b84a62', '#5d8a3c', '#3c93a8', '#a06a48', '#6a6fc0'];
const color = n => PALETTE[n % PALETTE.length];
// Classes take colours in order of appearance, so the ones on screen differ for as long as possible
const inks = new Map();
const classColor = cls => color(inks.get(cls) ?? inks.set(cls, inks.size).get(cls));
const LIMBS = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]];
const MAX_SIDE = 1280;

const state = {
  task: 'detect', backend: 'wasm',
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
    if (data.type === 'preparing') return status(`Preparing the ${INFO[data.task].name.toLowerCase()} model…`, 1);
    const mb = n => (n / 1e6).toFixed(1);
    return status(`Downloading the model: ${mb(data.loaded)}${data.total ? ` of ${mb(data.total)}` : ''} MB`, data.total ? data.loaded / data.total : 0);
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
worker.onerror = e => { busy = false; status(null); showError(`The model could not start in this browser. ${e.message || ''}`); };

function failed(data, job) {
  if (data.backend === 'webgpu') {
    // Drivers differ: when the GPU refuses, carry on with the CPU
    state.backend = 'wasm';
    $('backend').value = 'wasm';
    showError('The GPU could not run this model, so the page switched to the CPU.');
    console.warn(data.message);
    if (!waiting && job.picture) waiting = { ...job, task: state.task };
    return;
  }
  status(null);
  stopCamera();
  showError(data.message);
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
  status('Looking…', 0);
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
    showError('This file could not be opened as a picture. Try a JPEG, PNG or WebP file.');
  }
}

async function openSample() {
  const task = state.task;
  state.own = null;
  try {
    const res = await fetch(`samples/${INFO[task].sample}`);
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    if (task === state.task && !state.own && !state.stream) await openPicture(blob, false);
  } catch (e) {
    status(null);
    showError(`The sample picture could not be loaded (${e.message}).`);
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
  if (!navigator.mediaDevices?.getUserMedia) return showError('The camera needs a secure (https) page and a browser that supports it.');
  try {
    state.stream = await navigator.mediaDevices.getUserMedia({ video: { width: { ideal: 1280 }, height: { ideal: 720 } }, audio: false });
    video.srcObject = state.stream;
    await video.play();
    $('camera').lastElementChild.textContent = 'Stop camera';
    if (!busy) grabFrame();
  } catch (e) {
    stopCamera();
    showError(e.name === 'NotAllowedError' ? 'The camera is blocked. Allow it in the address bar, then try again.' : `The camera could not start (${e.message}).`);
  }
}

function stopCamera() {
  if (!state.stream) return;
  for (const track of state.stream.getTracks()) track.stop();
  state.stream = null;
  $('camera').lastElementChild.textContent = 'Camera';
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
  const size = Math.max(15 * unit, 11 * zoom), names = LABELS[task];
  ctx.font = `600 ${size}px Inter, sans-serif`;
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
  ctx.strokeStyle = '#1e3932'; ctx.lineWidth = Math.max(2, view.width / 500); ctx.strokeRect(x, y, side, side);
}

// ---------- side panel ----------

const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

function renderResults() {
  const { result, task } = state, box = $('results'), names = LABELS[task];
  $('resultTitle').textContent = task === 'classify' ? 'Best five guesses' : 'Found';
  if (!result) return box.replaceChildren(el('p', { className: 'note', textContent: 'Waiting for the model.' }));
  if (task === 'classify') {
    return box.replaceChildren(...result.dets.map(d => {
      const fill = el('i');
      fill.style.width = `${d.score * 100}%`;
      return el('div', { className: 'guess' }, el('span', { textContent: names[d.cls] }), el('span', { textContent: `${(d.score * 100).toFixed(1)}%` }), el('div', {}, fill));
    }));
  }
  const counts = new Map();
  for (const d of result.dets) counts.set(d.cls, (counts.get(d.cls) || 0) + 1);
  for (const cls of state.hidden) if (!counts.has(cls)) counts.set(cls, 0);
  if (!counts.size) return box.replaceChildren(el('p', { className: 'note', textContent: 'Nothing above this confidence. Lower the slider, or try another picture.' }));
  const focused = document.activeElement?.dataset?.cls;
  const chips = [...counts].sort((a, b) => b[1] - a[1]).map(([cls, n]) => {
    const dot = el('i');
    dot.style.background = task === 'segment' || task === 'pose' ? '#8a8a8a' : classColor(cls);
    const chip = el('button', { className: 'chip', type: 'button', title: 'Show or hide' }, dot, `${names[cls]} `, el('b', { textContent: n }));
    chip.dataset.cls = cls;
    chip.setAttribute('aria-pressed', String(!state.hidden.has(cls)));
    chip.onclick = () => { state.hidden.has(cls) ? state.hidden.delete(cls) : state.hidden.add(cls); render(); };
    return chip;
  });
  box.replaceChildren(el('div', { className: 'chips' }, ...chips));
  if (focused) chips.find(c => c.dataset.cls === focused)?.focus();
}

function renderTimes() {
  const t = state.result?.timing, ms = v => (v == null ? '–' : `${v < 10 ? v.toFixed(1) : Math.round(v)} ms`);
  const rows = [['Fit the picture', t?.pre], ['Run the network', t?.infer], ['Read the answer', t?.post], ['Total', t && t.pre + t.infer + t.post]];
  $('times').replaceChildren(...rows.map(([name, v], i) =>
    el('div', { className: i === 3 ? 'total' : '' }, el('dt', { textContent: name }), el('dd', { textContent: ms(v) }))));
}

function renderSteps() {
  $('steps').replaceChildren(...INFO[state.task].steps(state.result).map(([title, text, code]) =>
    el('li', {}, el('h3', { textContent: title }), el('p', { textContent: text }), el('code', { textContent: code }))));
}

// ---------- controls ----------

function setTask(task) {
  state.task = task;
  state.result = null;
  state.hidden.clear();
  inks.clear();
  history.replaceState(null, '', `#${task}`);
  for (const tab of $('tabs').children) {
    const on = tab.dataset.task === task;
    tab.setAttribute('aria-selected', String(on));
    tab.tabIndex = on ? 0 : -1;
    if (on) $('panel').setAttribute('aria-labelledby', tab.id);
  }
  $('exTitle').textContent = INFO[task].title;
  $('exLead').textContent = INFO[task].lead;
  $('exTry').textContent = INFO[task].try;
  $('controls').hidden = task === 'classify';
  showError();
  status('Loading…', 0);
  if (state.stream) { render(); if (!busy) grabFrame(); }
  else if (state.own) setPicture(state.own);
  else { render(); openSample(); }
}

for (const [task, { name }] of Object.entries(INFO)) {
  const tab = el('button', { id: `tab-${task}`, type: 'button', textContent: name });
  tab.dataset.task = task;
  tab.setAttribute('role', 'tab');
  tab.setAttribute('aria-controls', 'panel');
  tab.onclick = () => task !== state.task && setTask(task);
  $('tabs').append(tab);
}
$('tabs').onkeydown = e => {
  const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (!step) return;
  const tabs = [...$('tabs').children], to = tabs[(tabs.findIndex(t => t.dataset.task === state.task) + step + tabs.length) % tabs.length];
  setTask(to.dataset.task);
  to.focus();
};

function showSliders() {
  $('confOut').textContent = `${Math.round($('conf').value * 100)}%`;
  $('iouOut').textContent = (+$('iou').value).toFixed(2);
}
for (const id of ['conf', 'iou']) $(id).oninput = () => { showSliders(); if (state.result && !state.stream) request('post'); };
$('raw').onchange = render;
$('backend').onchange = () => {
  state.backend = $('backend').value;
  showError();
  if (state.picture && !state.stream) { status('Loading…', 0); request('run', state.picture); }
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

showSliders();
await chooseBackend();
document.fonts?.load('600 15px Inter').then(() => state.result && render());
setTask(INFO[location.hash.slice(1)] ? location.hash.slice(1) : 'detect');
