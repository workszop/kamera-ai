// "How does a chat do it?": the same photo and question, answered by the detector and by a chat model.
// Both sides are recordings. The detector ran in this page (size n, confidence 40%, overlap 0.45).

const PHOTO = 'samples/detect.jpg', WIDTH = 1280, HEIGHT = 850;
// [COCO class index, score, x1, y1, x2, y2]
const FOUND = [[9,.828,155,99,184,160],[0,.796,539,351,634,578],[0,.724,391,363,502,588],[0,.682,982,361,1069,578],[0,.638,715,351,818,566],[0,.625,1228,323,1280,569],[0,.606,1131,352,1202,564],[5,.582,213,247,908,465],[0,.575,134,337,245,587],[9,.572,1259,28,1280,124],[0,.57,934,365,993,582],[0,.544,308,342,400,577],[24,.539,568,391,613,469],[0,.49,891,372,939,508],[0,.484,16,364,112,611],[0,.459,626,352,712,539],[0,.432,804,359,894,578],[0,.418,1093,347,1161,563],[26,.418,808,401,858,486],[25,.405,157,315,227,397]];
const PERSON = 0, UMBRELLA = 25, BUS = 5;
const FOCUS = { count: PERSON, scene: UMBRELLA, text: BUS, where: BUS }; // what each question is about
export const QUESTIONS = Object.keys(FOCUS);
const SIZES = [128, 64, 32];
const BLUE = '#177AA8', GRAPE = '#7A5AC2', YELLOW = '#FFD500', INK = '#1C1917';

const $ = id => document.getElementById(id);
const el = (tag, props = {}, ...children) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...children);
  return node;
};

const state = { question: 'count', words: 0, size: 64, patch: null, picks: {} };
const photo = new Image();
let texts, names, format;

const columns = () => Math.ceil(WIDTH / state.size);
const patches = () => columns() * Math.ceil(HEIGHT / state.size);
const words = () => texts.answers[state.question].split(' ');
const finished = () => state.words >= words().length;

// ---------- drawing ----------

function start(canvas) {
  canvas.width = WIDTH; canvas.height = HEIGHT;
  const c = canvas.getContext('2d');
  if (photo.complete && photo.naturalWidth) c.drawImage(photo, 0, 0, WIDTH, HEIGHT);
  return c;
}

function frame(c, [x1, y1, x2, y2], ink, width) {
  c.strokeStyle = '#fff'; c.lineWidth = width + 4; c.strokeRect(x1, y1, x2 - x1, y2 - y1);
  c.strokeStyle = ink; c.lineWidth = width; c.strokeRect(x1, y1, x2 - x1, y2 - y1);
}

function drawDetector() {
  const canvas = $('yoloView'), c = start(canvas), focus = FOCUS[state.question];
  c.fillStyle = 'rgba(28,25,23,.35)'; c.fillRect(0, 0, WIDTH, HEIGHT);
  c.strokeStyle = 'rgba(255,255,255,.75)'; c.lineWidth = 2;
  for (const [cls, , x1, y1, x2, y2] of FOUND) if (cls !== focus) c.strokeRect(x1, y1, x2 - x1, y2 - y1);
  const size = 15 * WIDTH / (canvas.clientWidth || 520);
  c.font = `600 ${size}px "IBM Plex Sans", sans-serif`; c.textBaseline = 'middle';
  for (const [cls, score, ...box] of FOUND.filter(f => f[0] === focus)) {
    const [x1, y1, x2, y2] = box;
    if (photo.naturalWidth) c.drawImage(photo, x1, y1, x2 - x1, y2 - y1, x1, y1, x2 - x1, y2 - y1);
    frame(c, box, BLUE, 5);
    if (cls === PERSON) continue; // fourteen labels would hide the people
    const text = `${names[cls]} ${Math.round(score * 100)}%`, w = c.measureText(text).width + size;
    c.fillStyle = BLUE; c.fillRect(x1, y1 - size * 1.6, w, size * 1.6);
    c.fillStyle = '#fff'; c.fillText(text, x1 + size / 2, y1 - size * 0.8);
  }
}

function drawPatches() {
  const c = start($('chatView')), s = state.size;
  c.strokeStyle = 'rgba(255,255,255,.8)'; c.lineWidth = s > 32 ? 3 : 1.5;
  c.beginPath();
  for (let x = s; x < WIDTH; x += s) { c.moveTo(x, 0); c.lineTo(x, HEIGHT); }
  for (let y = s; y < HEIGHT; y += s) { c.moveTo(0, y); c.lineTo(WIDTH, y); }
  c.stroke();
  if (state.question === 'where' && finished()) frame(c, texts.box, GRAPE, 7);
  const x = state.patch % columns() * s, y = Math.floor(state.patch / columns()) * s;
  c.strokeStyle = INK; c.lineWidth = 12; c.strokeRect(x, y, s, s);
  c.strokeStyle = YELLOW; c.lineWidth = 7; c.strokeRect(x, y, s, s);

  const zoom = $('patchView'), z = zoom.getContext('2d', { willReadFrequently: true });
  zoom.width = zoom.height = s;
  if (photo.naturalWidth) z.drawImage(photo, x, y, s, s, 0, 0, s, s);
  const pixels = z.getImageData(0, 0, 3, 1).data;
  $('patchText').textContent = texts.patch(format(state.patch + 1), format(patches()), s, format(s * s * 3), [...pixels].filter((_, i) => i % 4 < 3).slice(0, 6).join(', '));
}

// ---------- panels ----------

function press(box, items, current, act) {
  box.replaceChildren(...items.map(([key, label]) => {
    const b = el('button', { type: 'button', className: `chip${key === current ? ' on' : ''}`, textContent: label });
    b.dataset.key = key;
    b.setAttribute('aria-pressed', String(key === current));
    b.onclick = () => { act(key); [...box.children].find(n => n.dataset.key === String(key))?.focus(); };
    return b;
  }));
}

function render() {
  const { question } = state, section = $('chat');
  Object.assign(section.dataset, { question, words: state.words, patches: patches(), patch: state.patch + 1 });
  press($('chatQuestions'), QUESTIONS.map(q => [q, texts.questions[q]]), question, q => { state.question = q; state.words = 0; render(); });
  press($('patchSizes'), SIZES.map(s => [s, texts.pieces(format(Math.ceil(WIDTH / s) * Math.ceil(HEIGHT / s)))]), state.size, s => {
    // Stay on the same spot of the photo
    const x = state.patch % columns() * state.size, y = Math.floor(state.patch / columns()) * state.size;
    state.size = s;
    state.patch = Math.floor(y / s) * columns() + Math.floor(x / s);
    render();
  });

  const counts = new Map();
  for (const [cls] of FOUND) counts.set(cls, (counts.get(cls) || 0) + 1);
  $('yoloList').replaceChildren(...[...counts].sort((a, b) => b[1] - a[1]).map(([cls, n]) =>
    el('li', { className: cls === FOCUS[question] ? 'on' : '' }, `${names[cls]} `, el('b', { textContent: n }))));
  $('yoloNote').textContent = texts.detector[question];

  $('askText').textContent = texts.questions[question];
  $('answerText').textContent = state.words ? words().slice(0, state.words).join(' ') : texts.empty;
  $('nextWord').disabled = $('allWords').disabled = finished();
  $('verdict').hidden = !finished();
  $('verdictText').textContent = texts.verdicts[question];
  drawDetector();
  drawPatches();
}

function renderCases() {
  $('cases').replaceChildren(...texts.cases.map(([text, right, why], i) => {
    const pick = state.picks[i], row = el('li', { className: 'card' }), choices = el('div', { className: 'chips' });
    row.dataset.state = pick ? (pick === right ? 'right' : 'wrong') : 'open';
    press(choices, [['yolo', texts.yolo], ['chat', texts.chat]], pick, key => { state.picks[i] = key; renderCases(); $('cases').children[i].querySelector(`[data-key=${key}]`).focus(); });
    row.append(el('p', { textContent: text }), choices);
    if (pick) row.append(el('p', { className: `answer ${pick === right ? 'yes' : 'no'}`, role: 'status' }, el('b', { textContent: pick === right ? texts.yes : texts.no }), ` ${why}`));
    return row;
  }));
}

export function showChat(t, classNames, lang) {
  texts = t.chat; names = classNames;
  format = n => n.toLocaleString(lang, { useGrouping: 'always' });
  state.words = 0;
  $('chatSteps').replaceChildren(...texts.steps.map(([title, text]) =>
    el('li', { className: 'card' }, el('div', { className: 'card-head' }, el('h3', { textContent: title })), el('div', { className: 'card-body' }, el('p', { textContent: text })))));
  const row = (tag, cells) => el('tr', {}, ...cells.map(text => el(tag, { textContent: text })));
  $('chatTable').replaceChildren(el('thead', {}, row('th', texts.th)), el('tbody', {}, ...texts.rows.map(cells => row('td', cells))));
  $('chatNote').innerHTML = texts.note;
  render();
  renderCases();
}

export const redrawChat = () => texts && render();

// ---------- controls ----------

state.patch = 5 * columns() + 3; // starts on the raised pillow
$('nextWord').onclick = () => { state.words++; render(); };
$('allWords').onclick = () => { state.words = words().length; render(); };
$('chatView').onclick = e => {
  const r = $('chatView').getBoundingClientRect(), at = (v, from, side, full) => Math.min(full - 1, Math.max(0, (v - from) / side * full));
  state.patch = Math.floor(at(e.clientY, r.top, r.height, HEIGHT) / state.size) * columns() + Math.floor(at(e.clientX, r.left, r.width, WIDTH) / state.size);
  render();
};
$('chatView').onkeydown = e => {
  const step = { ArrowRight: 1, ArrowLeft: -1, ArrowDown: columns(), ArrowUp: -columns() }[e.key], to = state.patch + step;
  if (!step) return;
  e.preventDefault();
  if (to >= 0 && to < patches()) { state.patch = to; render(); }
};
photo.onload = () => texts && render();
photo.src = PHOTO;
