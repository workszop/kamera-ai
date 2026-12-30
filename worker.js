// Runs the network off the main thread, so the page stays responsive.
import * as ort from './vendor/ort/ort.webgpu.min.mjs';
import { TASKS, letterboxTensor, classifierTensor, postprocess } from './vision.js';

ort.env.wasm.wasmPaths = new URL('vendor/ort/', import.meta.url).href;
ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
ort.env.logLevel = 'error';

const weights = new Map();   // task -> Promise<Uint8Array>
const sessions = new Map();  // backend/task -> Promise<session>
let last = null;             // raw outputs of the latest picture, so the sliders need no new run

function fetchWeights(task) {
  if (!weights.has(task)) {
    const job = download(task);
    job.catch(() => weights.delete(task));
    weights.set(task, job);
  }
  return weights.get(task);
}

async function download(task) {
  const res = await fetch(new URL(`models/${TASKS[task].file}`, import.meta.url));
  if (!res.ok) throw Object.assign(new Error('download'), { http: res.status });
  const total = Number(res.headers.get('content-length')) || 0;
  const parts = [], reader = res.body.getReader();
  let loaded = 0;
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    parts.push(value);
    loaded += value.length;
    postMessage({ type: 'progress', task, loaded, total });
  }
  return new Uint8Array(await new Blob(parts).arrayBuffer());
}

function getSession(task, backend) {
  const key = `${backend}/${task}`;
  if (!sessions.has(key)) {
    const job = (async () => {
      const bytes = await fetchWeights(task);
      postMessage({ type: 'preparing', task });
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: [backend], graphOptimizationLevel: 'all',
      });
      // The first run compiles GPU shaders. Do it here, so that the timings shown are fair.
      const size = TASKS[task].size;
      const warm = await session.run({ images: new ort.Tensor('float32', new Float32Array(3 * size * size), [1, 3, size, size]) });
      for (const t of Object.values(warm)) t.dispose();
      return session;
    })();
    job.catch(() => sessions.delete(key));
    sessions.set(key, job);
  }
  return sessions.get(key);
}

function preprocess(bitmap, task) {
  const { size } = TASKS[task], { width, height } = bitmap;
  const pixels = (w, h, draw) => {
    const ctx = new OffscreenCanvas(w, h).getContext('2d', { willReadFrequently: true });
    draw(ctx);
    return ctx.getImageData(0, 0, w, h).data;
  };
  if (task !== 'classify') {
    return letterboxTensor(pixels(width, height, ctx => ctx.drawImage(bitmap, 0, 0)), width, height, size);
  }
  // Short side to 256, then the central 224 x 224
  const scale = 256 / Math.min(width, height), w = Math.trunc(width * scale), h = Math.trunc(height * scale);
  return classifierTensor(pixels(size, size, ctx => {
    ctx.imageSmoothingQuality = 'high';
    ctx.drawImage(bitmap, Math.round((size - w) / 2), Math.round((size - h) / 2), w, h);
  }), size);
}

function finish(id, options, timing) {
  const start = performance.now();
  const result = postprocess(last.task, last.out, last.dims, { width: last.width, height: last.height, ...options });
  timing.post = performance.now() - start;
  postMessage({ type: 'result', id, task: last.task, dims: last.dims, timing, ...result });
}

async function run({ id, task, backend, bitmap, options }) {
  const session = await getSession(task, backend);
  const { size } = TASKS[task], { width, height } = bitmap;
  const t0 = performance.now();
  const input = new ort.Tensor('float32', preprocess(bitmap, task), [1, 3, size, size]);
  bitmap.close();
  const t1 = performance.now();
  const result = await session.run({ images: input });
  const t2 = performance.now();
  const out = {}, dims = {};
  for (const [name, tensor] of Object.entries(result)) {
    out[name] = tensor.data;
    dims[name] = [...tensor.dims];
  }
  last = { task, out, dims, width, height };
  finish(id, options, { pre: t1 - t0, infer: t2 - t1, post: 0, backend });
}

let queue = Promise.resolve();
self.onmessage = ({ data }) => {
  queue = queue.then(async () => {
    try {
      if (data.type === 'run') await run(data);
      else if (last?.task === data.task) finish(data.id, data.options, {});
      else postMessage({ type: 'result', id: data.id, stale: true });
    } catch (error) {
      postMessage({ type: 'error', id: data.id, backend: data.backend, message: error?.message || String(error), http: error?.http });
    }
  });
};
