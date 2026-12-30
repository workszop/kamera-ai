// Pre- and post-processing for LibreYOLO26, ported from the Python library
// (github.com/LibreYOLO/libreyolo, libreyolo/{preprocess,postprocess}/libreyolo26.py).
// Pure functions on typed arrays: no DOM, no ONNX Runtime.

export const TASKS = {
  detect:   { size: 640,  file: 'LibreYOLO26n.onnx' },
  segment:  { size: 640,  file: 'LibreYOLO26n-seg.onnx',  qualityWeight: 0.65 },
  pose:     { size: 640,  file: 'LibreYOLO26n-pose.onnx', qualityWeight: 0.8 },
  obb:      { size: 1024, file: 'LibreYOLO26n-obb.onnx',  qualityWeight: 0.8 },
  classify: { size: 224,  file: 'LibreYOLO26n-cls.onnx' },
};

const MAX_DET = 300;
const MAX_CANDIDATES = 10000;
const MAX_SHOWN_CANDIDATES = 3000;
const MEAN = [0.485, 0.456, 0.406], STD = [0.229, 0.224, 0.225];

const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

// ---------- before the network ----------

/** Rounds .5 to the even neighbour, as Python does. One row more or less would shift the picture. */
const round = v => (v % 1 === 0.5 ? 2 * Math.round(v / 2) : Math.round(v));

/** Scale and padding that fit a width x height picture, centred, into a square input. */
export function letterbox(width, height, size) {
  const ratio = Math.min(size / height, size / width);
  const w = Math.max(1, round(width * ratio)), h = Math.max(1, round(height * ratio));
  return { ratio, w, h, left: Math.floor((size - w) / 2), top: Math.floor((size - h) / 2) };
}

/**
 * RGBA picture -> letterboxed planar RGB floats, 0..1. Same bilinear sampling as OpenCV, which
 * the model was trained with. Canvas scaling differs per browser and shifts borderline results.
 */
export function letterboxTensor(rgba, width, height, size) {
  const { w, h, left, top } = letterbox(width, height, size), n = size * size;
  const out = new Float32Array(3 * n).fill(114 / 255);
  const axis = (length, from) => Array.from({ length }, (_, i) => {
    const f = clamp((i + 0.5) * from / length - 0.5, 0, from - 1), a = Math.floor(f);
    return [a, Math.min(a + 1, from - 1), f - a];
  });
  const xs = axis(w, width), ys = axis(h, height);
  for (let y = 0; y < h; y++) {
    const [y0, y1, ty] = ys[y];
    for (let x = 0; x < w; x++) {
      const [x0, x1, tx] = xs[x], o = (y + top) * size + x + left;
      const a = 4 * (y0 * width + x0), b = 4 * (y0 * width + x1), c = 4 * (y1 * width + x0), d = 4 * (y1 * width + x1);
      for (let k = 0; k < 3; k++) {
        const v = (rgba[a + k] * (1 - tx) + rgba[b + k] * tx) * (1 - ty) + (rgba[c + k] * (1 - tx) + rgba[d + k] * tx) * ty;
        out[k * n + o] = Math.round(v) / 255;
      }
    }
  }
  return out;
}

/** RGBA bytes -> planar RGB floats, normalised with the ImageNet statistics for the classifier. */
export function classifierTensor(rgba, size) {
  const n = size * size, out = new Float32Array(3 * n);
  for (let c = 0; c < 3; c++) {
    const scale = 1 / (255 * STD[c]), shift = MEAN[c] / STD[c];
    for (let i = 0, p = c, o = c * n; i < n; i++, p += 4, o++) out[o] = rgba[p] * scale - shift;
  }
  return out;
}

// ---------- after the network ----------

const fuse = (score, quality, w) =>
  clamp(score, 1e-7, 1) ** (1 - w) * clamp(quality, 1e-7, 1) ** w;

/**
 * @param out  {name: Float32Array} network outputs of one image
 * @param dims {name: number[]}     their shapes
 * @returns {{dets: object[], candidates: object[], cells: number, candidateCount: number}}
 */
export function postprocess(task, out, dims, { width, height, conf, iou }) {
  if (task === 'classify') return classify(out.output);
  const size = TASKS[task].size, box = letterbox(width, height, size);
  return task === 'obb'
    ? oriented(out, dims, box, conf, iou)
    : upright(task, out, dims, box, width, height, conf, iou);
}

function classify(logits) {
  let max = -Infinity;
  for (const v of logits) if (v > max) max = v;
  const e = Float64Array.from(logits, v => Math.exp(v - max));
  const sum = e.reduce((a, b) => a + b, 0);
  const dets = [...e.keys()].sort((a, b) => e[b] - e[a]).slice(0, 5)
    .map(cls => ({ cls, score: e[cls] / sum }));
  return { dets, candidates: [], cells: logits.length, candidateCount: logits.length };
}

function upright(task, out, dims, box, width, height, conf, iou) {
  const { boxes, scores, quality } = out;
  const cells = dims.scores[1], classes = dims.scores[2];
  const { ratio, left, top } = box;
  const toImage = i => [
    clamp((boxes[4 * i] - left) / ratio, 0, width), clamp((boxes[4 * i + 1] - top) / ratio, 0, height),
    clamp((boxes[4 * i + 2] - left) / ratio, 0, width), clamp((boxes[4 * i + 3] - top) / ratio, 0, height),
  ];

  let found = [];
  for (let i = 0; i < cells; i++) {
    let final = null;
    for (let c = 0, s = i * classes; c < classes; c++, s++) {
      if (!(scores[s] > conf)) continue;
      final ??= toImage(i);
      if (!(final[2] > final[0] && final[3] > final[1])) break; // lies in the grey padding
      found.push({ cell: i, cls: c, score: scores[s], box: final });
    }
  }
  found.sort((a, b) => b.score - a.score);
  found = found.slice(0, MAX_CANDIDATES);

  // Overlap is measured on the network's own boxes, before clipping to the picture.
  const raw = found.map(d => boxes.subarray(4 * d.cell, 4 * d.cell + 4));
  let dets = nms(found, (a, b) => boxIoU(raw[a], raw[b]), iou);

  const w = TASKS[task].qualityWeight;
  if (w) {
    dets = dets.map(d => ({ ...d, score: fuse(d.score, quality[d.cell], w) }))
      .filter(d => d.score > conf).sort((a, b) => b.score - a.score);
  }
  if (task === 'segment') {
    for (const d of dets) d.mask = mask(d, out, dims, box, width, height);
  } else if (task === 'pose') {
    const k = dims.keypoints[2], kp = out.keypoints;
    for (const d of dets) {
      d.keypoints = Array.from({ length: k }, (_, j) => {
        const p = (d.cell * k + j) * 3;
        return [clamp((kp[p] - left) / ratio, 0, width), clamp((kp[p + 1] - top) / ratio, 0, height), kp[p + 2]];
      });
    }
  }
  return {
    dets, cells, candidateCount: found.length,
    candidates: found.slice(0, MAX_SHOWN_CANDIDATES).map(({ box, cls }) => ({ box, cls })),
  };
}

function oriented(out, dims, { ratio, left, top }, conf, iou) {
  const { boxes, scores, quality } = out;
  const cells = dims.scores[1], classes = dims.scores[2], w = TASKS.obb.qualityWeight;
  let found = [];
  for (let i = 0; i < cells; i++) {
    for (let c = 0, s = i * classes; c < classes; c++, s++) {
      if (!(scores[s] > conf)) continue;
      const score = fuse(scores[s], quality[i], w);
      const [x, y, bw, bh, angle] = boxes.subarray(5 * i, 5 * i + 5);
      if (!(score > conf && bw > 1e-3 && bh > 1e-3 && Number.isFinite(x + y + bw + bh + angle))) continue;
      const poly = corners((x - left) / ratio, (y - top) / ratio, bw / ratio, bh / ratio, angle);
      found.push({ cell: i, cls: c, score, poly, area: (bw * bh) / ratio ** 2, angle });
    }
  }
  found.sort((a, b) => b.score - a.score);
  found = found.slice(0, 5000);
  const dets = nms(found, (a, b) => polygonIoU(found[a], found[b]), iou);
  return {
    dets, cells, candidateCount: found.length,
    candidates: found.slice(0, MAX_SHOWN_CANDIDATES).map(({ poly, cls }) => ({ poly, cls })),
  };
}

/** Non-maximum suppression, class by class: keep the best box, drop those that overlap it too much. */
function nms(sorted, overlap, threshold) {
  const dropped = new Uint8Array(sorted.length), keep = [];
  for (let i = 0; i < sorted.length && keep.length < MAX_DET; i++) {
    if (dropped[i]) continue;
    keep.push(sorted[i]);
    for (let j = i + 1; j < sorted.length; j++) {
      if (!dropped[j] && sorted[j].cls === sorted[i].cls && overlap(i, j) > threshold) dropped[j] = 1;
    }
  }
  return keep;
}

function boxIoU(a, b) {
  const w = Math.min(a[2], b[2]) - Math.max(a[0], b[0]), h = Math.min(a[3], b[3]) - Math.max(a[1], b[1]);
  if (w <= 0 || h <= 0) return 0;
  const shared = w * h;
  return shared / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - shared);
}

function corners(x, y, w, h, angle) {
  const c = Math.cos(angle), s = Math.sin(angle);
  return [[-w, -h], [w, -h], [w, h], [-w, h]]
    .map(([dx, dy]) => [x + (dx * c - dy * s) / 2, y + (dx * s + dy * c) / 2]);
}

/** Shared area of two turned rectangles: clip one by each side of the other. */
function polygonIoU(a, b) {
  const [ax, ay] = a.poly[0], [bx, by] = b.poly[0];
  const reach = Math.hypot(a.poly[2][0] - ax, a.poly[2][1] - ay) + Math.hypot(b.poly[2][0] - bx, b.poly[2][1] - by);
  if (Math.hypot(ax - bx, ay - by) > reach) return 0;
  let shape = a.poly;
  for (let i = 0; i < 4 && shape.length; i++) {
    const p = b.poly[i], q = b.poly[(i + 1) % 4];
    const side = v => (q[0] - p[0]) * (v[1] - p[1]) - (q[1] - p[1]) * (v[0] - p[0]);
    const next = [];
    shape.forEach((v, n) => {
      const u = shape[(n + 1) % shape.length], sv = side(v), su = side(u);
      if (sv >= 0) next.push(v);
      if (sv >= 0 !== su >= 0) {
        const t = sv / (sv - su);
        next.push([v[0] + t * (u[0] - v[0]), v[1] + t * (u[1] - v[1])]);
      }
    });
    shape = next;
  }
  let twice = 0;
  shape.forEach((v, n) => { const u = shape[(n + 1) % shape.length]; twice += v[0] * u[1] - u[0] * v[1]; });
  const shared = Math.abs(twice) / 2;
  return shared / (a.area + b.area - shared);
}

/** One object's mask, cut to its box: 32 prototype pictures, mixed with the object's 32 numbers. */
function mask(det, out, dims, { ratio, left, top }, width, height) {
  const [, m, ph, pw] = dims.prototypes, protos = out.prototypes, size = TASKS.segment.size;
  const logits = new Float32Array(ph * pw);
  for (let k = 0; k < m; k++) {
    const c = out.mask_coefficients[det.cell * m + k];
    for (let i = 0, p = k * ph * pw; i < logits.length; i++, p++) logits[i] += c * protos[p];
  }
  // Pixels whose centre lies inside the box
  const [bx1, by1, bx2, by2] = det.box;
  const x1 = Math.max(0, Math.ceil(bx1 - 0.5)), y1 = Math.max(0, Math.ceil(by1 - 0.5));
  const x2 = Math.min(width - 1, Math.floor(bx2 - 0.5)), y2 = Math.min(height - 1, Math.floor(by2 - 0.5));
  const w = Math.max(0, x2 - x1 + 1), h = Math.max(0, y2 - y1 + 1), data = new Uint8Array(w * h);
  const at = (x, y) => (x < 0 || y < 0 || x >= pw || y >= ph ? 0 : logits[y * pw + x]);
  for (let y = 0; y < h; y++) {
    const fy = ((y + y1 + 0.5) * ratio + top) * ph / size - 0.5, iy = Math.floor(fy), ty = fy - iy;
    for (let x = 0; x < w; x++) {
      const fx = ((x + x1 + 0.5) * ratio + left) * pw / size - 0.5, ix = Math.floor(fx), tx = fx - ix;
      const v = (at(ix, iy) * (1 - tx) + at(ix + 1, iy) * tx) * (1 - ty)
        + (at(ix, iy + 1) * (1 - tx) + at(ix + 1, iy + 1) * tx) * ty;
      if (v > 0) data[y * w + x] = 1;
    }
  }
  return { x: x1, y: y1, w, h, data };
}
