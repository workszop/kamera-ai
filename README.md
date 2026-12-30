# Kamera AI

Five vision tasks in the browser: classification, detection, oriented boxes, pose and segmentation, on samples, your own pictures or the camera. For each task you can also label a picture yourself and see the entry a training dataset would store, which shows why some data is much harder to prepare than other data. Polish by default, English with the switch in the top bar or `?lang=en`. A sixth tab, "Czat" ([#chat](https://kamera-ai.warsztaty-ai.com/#chat)), compares the detector with a chat model on one photo; both sides are recordings, so it needs no API key. It runs the smallest [LibreYOLO26](https://github.com/LibreYOLO/libreyolo26) models (size n) on the visitor's own device, so pictures never leave it. It uses WebGPU when there is a real GPU and WASM otherwise.

Live at <https://kamera-ai.warsztaty-ai.com/>.

No build step. To run it locally: `python3 -m http.server`, then open <http://localhost:8000>. Opening the file directly will not work.

Before publishing a change to a script or stylesheet, raise the `?v=` numbers in `index.html` (`sed -i 's/\(css\|js\)?v=[0-9]*/\1?v=4/g' index.html`). Cloudflare caches those files for hours, so without it visitors get the new page with old code.

| File | What it does |
|------|--------------|
| `index.html`, `style.css`, `edulab.css` | the page and the edulab design tokens |
| `app.js` | drawing, controls, language switch |
| `i18n.js`, `labels.js` | all texts and class names, in Polish and English |
| `dataset.js`, `refs.js` | labelling exercises and their reference annotations |
| `chat.js` | detector and chat model compared on one photo, with recorded answers |
| `worker.js` | downloads and runs the ONNX models off the main thread |
| `vision.js` | pre- and post-processing, ported from the LibreYOLO Python library |
| `models/` | five ONNX files, 37 MB in total, each downloaded only when its tab is opened |
| `vendor/ort/` | ONNX Runtime Web 1.31.1 |

`tools/export_models.py` rebuilds the ONNX files from the official checkpoints. Weights are stored as FP16 to halve the download; the arithmetic stays FP32.

Third-party licences: LibreYOLO26 Apache-2.0 (`models/`), ONNX Runtime Web MIT (`vendor/ort/`), sample pictures CC0 or public domain (`samples/SOURCES.md`), Lucide icons ISC (`icons.js`). Fonts load from Google Fonts.
