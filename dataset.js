// "What the model learned from": the visitor labels a picture and sees the entry a dataset would store.
import { icon } from './icons.js';
import { LABELS } from './labels.js';
import { BOXES, PLANES, ELEPHANT, PLAYER, PLAYER_POINTS } from './refs.js';

export const TASKS = ['classify', 'detect', 'obb', 'pose', 'segment'];
export const TONE = { classify: 'grape', detect: 'blue', obb: 'yellow', pose: 'green', segment: 'ink' };
export const TASK_ICON = { classify: 'tag', detect: 'square-dashed', obb: 'rotate-3d', pose: 'person-standing', segment: 'pentagon' };
export const LIMBS = [[15, 13], [13, 11], [16, 14], [14, 12], [11, 12], [5, 11], [6, 12], [5, 6], [5, 7], [6, 8], [7, 9], [8, 10], [1, 2], [0, 1], [0, 2], [1, 3], [2, 4], [3, 5], [4, 6]];

// Canvas cannot read CSS variables: edulab yellow, ink and white
const YELLOW = '#FFD500', INK = '#1C1917', WHITE = '#FFFFFF', REF = '#7DF9FF';
const POINTS = 17, NEAR = 15; // px in the sample picture; the player is about 500 px tall

// ImageNet folder names (WordNet ids) and COCO category ids, as the original datasets use them
const WNID = { 281: 'n02123045', 282: 'n02123159', 290: 'n02128925', 291: 'n02129165', 292: 'n02129604', 340: 'n02391049' };
const COCO_ID = { 0: 1, 5: 6, 9: 10, 24: 27, 25: 28, 26: 31 };

const EX = { // crop = the part of the sample picture that is shown
  classify: { pic: 'classify.jpg', crop: [0, 0, 1280, 853], choices: [282, 292, 291, 340, 281, 290] },
  detect: { pic: 'detect.jpg', crop: [0, 0, 1280, 700], choices: [0, 5, 9, 24, 26, 25] },
  obb: { pic: 'orient.jpg', crop: [130, 140, 460, 540] },
  pose: { pic: 'pose.jpg', crop: [470, 190, 370, 540] },
  segment: { pic: 'segment.jpg', crop: [575, 300, 225, 160] },
};

const $ = id => document.getElementById(id);
const blank = () => ({ items: [], draft: [], hover: null, cls: null, clicks: 0, started: 0, spent: 0, ref: false, covered: false, closed: false, note: '' });
const saved = Object.fromEntries(TASKS.map(t => [t, blank()]));
const pictures = new Map();
let task = 'classify', texts, lang, s = saved.classify, view, ctx, scale = 1, drag = null;

const picture = name => {
  if (!pictures.has(name)) {
    const img = new Image();
    img.src = `samples/${name}`;
    pictures.set(name, img.decode().then(() => img));
  }
  return pictures.get(name);
};

// ---------- geometry ----------

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
const rect = ([x1, y1, x2, y2]) => [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
const bounds = p => [Math.min(...p.map(q => q[0])), Math.min(...p.map(q => q[1])), Math.max(...p.map(q => q[0])), Math.max(...p.map(q => q[1]))];
const area = p => Math.abs(p.reduce((sum, [x, y], i) => { const [u, v] = p[(i + 1) % p.length]; return sum + x * v - u * y; }, 0)) / 2;

function trace(c, points, open) {
  c.beginPath();
  points.forEach(([x, y], i) => (i ? c.lineTo(x, y) : c.moveTo(x, y)));
  if (!open) c.closePath();
}

/** Overlap of any two outlines, counted in pixels: what they share divided by what they cover together. */
export function overlap(a, b) {
  const [x1, y1, x2, y2] = bounds([...a, ...b]), k = Math.min(2, 500 / Math.max(x2 - x1, y2 - y1, 1));
  const w = Math.max(1, Math.ceil((x2 - x1) * k)), h = Math.max(1, Math.ceil((y2 - y1) * k));
  const fill = points => {
    const c = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
    c.setTransform(k, 0, 0, k, -x1 * k, -y1 * k);
    trace(c, points);
    c.fill();
    return c.getImageData(0, 0, w, h).data;
  };
  const p = fill(a), q = fill(b);
  let both = 0, any = 0;
  for (let i = 3; i < p.length; i += 4) { const u = p[i] > 127, v = q[i] > 127; both += u && v; any += u || v; }
  return any ? both / any : 0;
}

/** Nose, tail and one wing tip -> four corners */
function turnedBox([nose, tail, wing]) {
  const length = dist(nose, tail) || 1, nx = -(tail[1] - nose[1]) / length, ny = (tail[0] - nose[0]) / length;
  const half = Math.abs((wing[0] - nose[0]) * nx + (wing[1] - nose[1]) * ny);
  return [[nose, 1], [tail, 1], [tail, -1], [nose, -1]].map(([[x, y], side]) => [x + side * half * nx, y + side * half * ny]);
}

const percent = v => Math.round(v * 100);
const best = (shape, list) => Math.max(0, ...list.map(r => overlap(shape, r)));

// ---------- state changes ----------

function click() {
  s.clicks++;
  if (!s.started) s.started = performance.now();
}
/** One label is finished: note the time it took. The next one starts with the next click. */
function finish() { s.spent += (performance.now() - s.started) / 1000; s.started = 0; }

function choose(cls) {
  s.cls = cls;
  if (task === 'classify') {
    // The clock for a class starts when the picture appears, there is nothing to draw
    s.clicks++;
    s.spent = (performance.now() - s.shownAt) / 1000;
    s.items = [cls];
    s.note = t => (cls === 292 ? t.right : t.wrong);
  }
  draw();
}

function addBox(a, b) {
  const box = bounds([a, b]).map(Math.round), refs = BOXES.filter(r => r[0] === s.cls).map(r => rect(r.slice(1)));
  finish();
  s.items.push({ cls: s.cls, box });
  const v = percent(best(rect(box), refs));
  s.note = t => (v < 10 ? t.noMatch : t.iou(v));
}

function addPlane() {
  const poly = turnedBox(s.draft);
  finish();
  s.items.push(poly);
  s.draft = [];
  const v = percent(best(poly, PLANES)), waste = Math.round((area(rect(bounds(poly))) / area(poly) - 1) * 100);
  s.note = t => `${v < 10 ? t.noMatch : t.iou(v)} ${t.waste(waste)}`;
}

function addPoint(p, v) {
  s.items.push(v ? [Math.round(p[0]), Math.round(p[1]), v] : [0, 0, 0]);
  s.covered = false;
  if (s.items.length < POINTS) return;
  finish();
  const placed = s.items.map((q, i) => [q, i]).filter(([q]) => q[2]);
  const ok = placed.filter(([q, i]) => dist(q, PLAYER_POINTS[i]) <= NEAR).length;
  // Pairs are (1,2), (3,4) … (15,16): does the other side fit better?
  const pairs = placed.filter(([, i]) => i >= 5), other = i => (i % 2 ? i + 1 : i - 1);
  const swapped = pairs.filter(([q, i]) => dist(q, PLAYER_POINTS[other(i)]) < dist(q, PLAYER_POINTS[i])).length > pairs.length / 2;
  s.note = t => `${t.pointsDone(ok, POINTS)}${swapped ? ` ${t.swapped}` : ''}`;
}

function closeOutline() {
  if (s.draft.length < 3) return;
  finish();
  s.closed = true;
  s.items = [s.draft.map(p => p.map(Math.round))];
  const v = percent(overlap(s.items[0], ELEPHANT)), n = s.items[0].length;
  s.note = t => t.outlineDone(v, n);
}

function undo() {
  if (task === 'segment') { s.closed = false; s.items = []; s.draft.pop(); if (s.draft.length && !s.started) s.started = performance.now(); }
  else if (s.draft.length) s.draft.pop();
  else s.items.pop();
  if (!s.items.length && !s.draft.length) s.started = 0;
  s.note = '';
  draw();
}

function clear() {
  const { cls, ref } = s;
  s = saved[task] = { ...blank(), cls: task === 'classify' ? null : cls, ref, shownAt: performance.now() };
  draw();
}

// ---------- pointer ----------

const at = e => {
  const r = view.getBoundingClientRect(), [x, y, w, h] = EX[task].crop;
  const px = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width)), py = Math.min(1, Math.max(0, (e.clientY - r.top) / r.height));
  return [x + px * w, y + py * h];
};
/** Size of one screen pixel in the picture */
const unit = () => EX[task].crop[2] / (view.clientWidth || 1);

function down(e) {
  if (task !== 'detect' || e.button) return;
  view.setPointerCapture(e.pointerId);
  drag = [at(e), at(e)];
  click();
}
function move(e) {
  if (drag) drag[1] = at(e);
  else if ((task === 'obb' || task === 'segment') && s.draft.length && !s.closed) s.hover = at(e);
  else return;
  draw(true);
}
function up() {
  if (!drag) return;
  const [a, b] = drag;
  drag = null;
  if (Math.min(Math.abs(a[0] - b[0]), Math.abs(a[1] - b[1])) > 4 * unit()) addBox(a, b);
  draw();
}
function press(e) {
  const p = at(e);
  if (task === 'obb') {
    click();
    s.hover = null;
    s.draft.push(p);
    if (s.draft.length === 3) addPlane();
  } else if (task === 'pose' && s.items.length < POINTS) {
    click();
    addPoint(p, s.covered ? 1 : 2);
  } else if (task === 'segment' && !s.closed) {
    click();
    s.hover = null;
    if (s.draft.length > 2 && dist(p, s.draft[0]) < 10 * unit()) closeOutline();
    else s.draft.push(p);
  } else return;
  draw();
}

// ---------- drawing ----------

function stroke(c, points, u, { ink = YELLOW, open = false, dash = null, fill = null } = {}) {
  trace(c, points, open);
  if (fill) { c.fillStyle = fill; c.fill(); }
  c.lineJoin = 'round';
  c.setLineDash([]);
  c.strokeStyle = INK; c.lineWidth = 5 * u; c.stroke();
  if (dash) c.setLineDash(dash.map(d => d * u));
  c.strokeStyle = ink; c.lineWidth = 2.5 * u; c.stroke();
  c.setLineDash([]);
}
function dots(c, points, u, ink = YELLOW, size = 4) {
  for (const [x, y] of points) {
    c.beginPath(); c.arc(x, y, size * u, 0, 7);
    c.fillStyle = ink; c.fill();
    c.strokeStyle = INK; c.lineWidth = 1.5 * u; c.stroke();
  }
}
function skeleton(c, points, u, ink) {
  for (const [a, b] of LIMBS) if (points[a]?.[2] && points[b]?.[2]) stroke(c, [points[a], points[b]], u, { ink, open: true });
  dots(c, points.filter(p => p[2] === 2), u, ink);
  dots(c, points.filter(p => p[2] === 1), u, WHITE);
}

function fit(canvas, [x, y, w, h], width) {
  const k = width / w;
  canvas.width = Math.round(w * k);
  canvas.height = Math.round(h * k);
  const c = canvas.getContext('2d');
  c.setTransform(k, 0, 0, k, -x * k, -y * k);
  c.imageSmoothingQuality = 'high';
  return c;
}

async function draw(canvasOnly) {
  const now = task, { pic, crop } = EX[now], img = await picture(pic);
  if (now !== task) return;
  if (!canvasOnly) renderPanel();
  ctx.drawImage(img, 0, 0);
  const u = unit();
  if (s.ref) {
    const ref = { ink: REF, dash: [7, 5] };
    if (task === 'detect') for (const r of BOXES) stroke(ctx, rect(r.slice(1)), u, ref);
    if (task === 'obb') for (const r of PLANES) stroke(ctx, r, u, ref);
    if (task === 'segment') { stroke(ctx, ELEPHANT, u, ref); dots(ctx, ELEPHANT, u, REF, 3); }
    if (task === 'pose') skeleton(ctx, PLAYER_POINTS, u, REF);
  }
  if (task === 'detect') {
    for (const { box } of s.items) stroke(ctx, rect(box), u);
    if (drag) stroke(ctx, rect(bounds(drag)), u);
  }
  if (task === 'obb') {
    for (const poly of s.items) stroke(ctx, poly, u);
    const d = s.hover ? [...s.draft, s.hover] : s.draft;
    if (d.length === 3) stroke(ctx, turnedBox(d), u);
    else if (d.length === 2) stroke(ctx, d, u, { open: true });
    dots(ctx, s.draft, u);
  }
  if (task === 'pose') skeleton(ctx, s.items, u, YELLOW);
  if (task === 'segment') {
    const d = s.hover && !s.closed ? [...s.draft, s.hover] : s.draft;
    if (d.length > 1) stroke(ctx, d, u, { open: !s.closed, fill: s.closed ? 'rgba(255,213,0,.35)' : null });
    dots(ctx, s.draft, u);
  }
}

// ---------- the panel next to the picture ----------

const name = cls => LABELS[lang][task][cls];

function record() {
  if (task === 'classify') return s.items.length ? `train/${WNID[s.cls]}/0001.jpg\n\n${WNID[s.cls]} = ${LABELS.en.classify[s.cls]}` : 'train/…/0001.jpg';
  if (task === 'detect') return `"annotations": [${s.items.map(o => `\n  {"category_id": ${COCO_ID[o.cls]}, "bbox": [${[o.box[0], o.box[1], o.box[2] - o.box[0], o.box[3] - o.box[1]].join(', ')}]}`).join(',')}\n]`;
  if (task === 'obb') return `x1 y1 x2 y2 x3 y3 x4 y4 category difficult\n${s.items.map(o => `${o.flat().map(v => v.toFixed(1)).join(' ')} plane 0`).join('\n')}`;
  if (task === 'pose') return `{"category_id": 1,\n "num_keypoints": ${s.items.filter(q => q[2]).length},\n "keypoints": [${s.items.map(q => q.join(',')).join(', ')}]}`;
  return `{"category_id": 22,\n "iscrowd": 0,\n "segmentation": [[${s.draft.map(q => q.map(Math.round).join(',')).join(', ')}]]}`;
}

/** Class name counts as one value */
const stored = () => ({ classify: s.items.length, detect: s.items.length * 5, obb: s.items.length * 9, pose: s.items.length ? 1 + s.items.length * 3 : 0, segment: s.draft.length ? 1 + s.draft.length * 2 : 0 })[task];

function instruction(t) {
  if (task === 'classify') return t.pick;
  if (task === 'detect') return s.items.length ? t.boxCount(s.items.length, BOXES.length) : t.box;
  if (task === 'obb') return t.axis[s.draft.length];
  if (task === 'pose') return s.items.length < POINTS ? t.point(s.items.length + 1, texts.points[s.items.length]) : t.done;
  if (s.closed) return t.done;
  return s.draft.length ? t.outlineMore(s.draft.length) : t.outline;
}

function button(label, glyph, onclick, props = {}) {
  const b = Object.assign(document.createElement('button'), { type: 'button', className: 'btn-ghost', onclick, ...props });
  b.innerHTML = glyph ? icon(glyph) : '';
  b.append(label);
  return b;
}

function renderPanel() {
  const { ui, ex } = texts, { choices } = EX[task];
  $('exTask').innerHTML = instruction(ex);
  const focus = document.activeElement?.dataset?.key;

  $('exChoices').hidden = !choices;
  $('exChoices').replaceChildren(...(choices || []).map(cls => {
    const b = Object.assign(document.createElement('button'), { type: 'button', className: `chip${s.cls === cls ? ' on' : ''}`, textContent: name(cls), onclick: () => choose(cls) });
    b.dataset.key = `c${cls}`;
    b.setAttribute('aria-pressed', String(s.cls === cls));
    return b;
  }));

  const empty = !s.items.length && !s.draft.length, actions = [];
  if (task === 'segment' && !s.closed) actions.push(button(ui.close, 'check', () => { closeOutline(); draw(); }, { className: 'edu-btn', disabled: s.draft.length < 3 }));
  if (task === 'pose' && s.items.length < POINTS) {
    const box = Object.assign(document.createElement('input'), { type: 'checkbox', checked: s.covered, onchange: () => { s.covered = box.checked; } });
    const label = Object.assign(document.createElement('label'), { className: 'check' });
    label.append(box, ui.covered);
    actions.push(label, button(ui.skip, '', () => { click(); addPoint(null, 0); draw(); }));
  }
  if (task !== 'classify') {
    actions.push(button(ui.undo, 'undo-2', undo, { disabled: empty }), button(s.ref ? ui.hideRef : ui.showRef, 'eye', () => { s.ref = !s.ref; draw(); }));
  }
  actions.push(button(ui.clear, 'trash-2', clear, { disabled: empty }));
  actions.forEach((a, i) => { a.dataset.key = `a${i}`; });
  $('exActions').replaceChildren(...actions);
  if (focus) document.querySelector(`#exStage [data-key="${focus}"]`)?.focus();

  $('exCode').textContent = record();
  const done = task === 'pose' ? +(s.items.length === POINTS) : task === 'segment' ? +s.closed : s.items.length, each = done && s.spent ? s.spent / done : 0;
  $('exCounters').innerHTML = [[ui.clicks, s.clicks], [ui.numbers, stored()], [ui.perItem, each ? ui.seconds(each) : '–'], [ui.per1000, each ? ui.hours(each) : '–']]
    .map(([k, v]) => `<div><dt>${k}</dt><dd>${v}</dd></div>`).join('');
  $('exFeedback').hidden = !s.note;
  $('exFeedback').textContent = s.note ? s.note(ex) : '';
}

/** Shows the exercise of one task, in one language. */
export function showExercise(nextTask, nextTexts, nextLang) {
  const changed = task !== nextTask || !view;
  if (changed && view) { s.hover = null; drag = null; }
  [task, texts, lang] = [nextTask, nextTexts, nextLang];
  s = saved[task];
  if (task === 'detect') s.cls ??= 0;
  s.shownAt ??= performance.now();
  if (!view) {
    view = $('exView');
    view.addEventListener('pointerdown', down);
    view.addEventListener('pointermove', move);
    view.addEventListener('pointerup', up);
    view.addEventListener('pointercancel', () => { drag = null; draw(); });
    view.addEventListener('click', press);
    addEventListener('resize', () => draw(true));
  }
  if (changed) {
    ctx = fit(view, EX[task].crop, task === 'pose' ? 900 : 1280);
    view.style.touchAction = task === 'detect' ? 'none' : 'manipulation';
    view.classList.toggle('still', task === 'classify');
  }
  view.setAttribute('aria-label', texts.tasks[task].title);
  draw();
}

// ---------- one player, five kinds of label ----------

/** Smallest turned rectangle around an outline */
function tightBox(points) {
  let win = null;
  for (let d = 0; d < 90; d++) {
    const a = d * Math.PI / 180, c = Math.cos(a), n = Math.sin(a), [x1, y1, x2, y2] = bounds(points.map(([x, y]) => [x * c + y * n, y * c - x * n]));
    const size = (x2 - x1) * (y2 - y1);
    if (!win || size < win.size) win = { size, poly: rect([x1, y1, x2, y2]).map(([x, y]) => [x * c - y * n, x * n + y * c]) };
  }
  return win.poly;
}

/** Values per label, class name included. The outline is counted from the one that is drawn. */
export const VALUES = { classify: 1, detect: 1 + 4, obb: 1 + 8, pose: 1 + POINTS * 3, segment: 1 + PLAYER.length * 2 };

export async function drawComparison(canvas, kind, word) {
  const img = await picture('pose.jpg'), crop = [414, 190, 433, 560], c = fit(canvas, crop, 400), u = 1.5;
  c.drawImage(img, 0, 0);
  if (kind === 'classify') {
    c.font = '600 34px "IBM Plex Sans", sans-serif';
    const w = c.measureText(word).width + 32, x = crop[0] + (crop[2] - w) / 2, y = crop[1] + crop[3] - 80;
    c.fillStyle = YELLOW; c.fillRect(x, y, w, 52);
    c.fillStyle = INK; c.textBaseline = 'middle'; c.fillText(word, x + 16, y + 27);
  }
  if (kind === 'detect') stroke(c, rect(bounds(PLAYER)), u);
  if (kind === 'obb') stroke(c, tightBox(PLAYER), u);
  if (kind === 'pose') skeleton(c, PLAYER_POINTS, u, YELLOW);
  if (kind === 'segment') { stroke(c, PLAYER, u, { fill: 'rgba(255,213,0,.35)' }); dots(c, PLAYER, u, YELLOW, 2.6); }
}
