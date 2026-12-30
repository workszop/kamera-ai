# Kamera AI

Five vision tasks in the browser: detection, segmentation, pose, oriented boxes and classification, on samples, your own pictures or the camera. It runs the smallest [LibreYOLO26](https://github.com/LibreYOLO/libreyolo26) models (size n) on the visitor's own device, so pictures never leave it. It uses WebGPU when there is a real GPU and WASM otherwise.

No build step. To run it locally: `python3 -m http.server`, then open <http://localhost:8000>. Opening the file directly will not work.

| File | What it does |
|------|--------------|
| `index.html`, `style.css` | the page |
| `app.js` | drawing, controls, explanations |
| `worker.js` | downloads and runs the ONNX models off the main thread |
| `vision.js` | pre- and post-processing, ported from the LibreYOLO Python library |
| `models/` | five ONNX files, 37 MB in total, each downloaded only when its tab is opened |
| `vendor/ort/` | ONNX Runtime Web 1.31.1 |

`tools/export_models.py` rebuilds the ONNX files from the official checkpoints. Weights are stored as FP16 to halve the download; the arithmetic stays FP32.

Third-party licences: LibreYOLO26 Apache-2.0 (`models/`), ONNX Runtime Web MIT (`vendor/ort/`), sample pictures CC0 or public domain (`samples/SOURCES.md`), Inter font OFL (`fonts/`).
