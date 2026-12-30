"""Export the LibreYOLO26-n checkpoints to the ONNX files used by this site.

    pip install "libreyolo[onnx]"
    python tools/export_models.py            # all five tasks

Weights are stored as FP16 and cast back to FP32 when the model loads. That halves the
download, while the arithmetic stays FP32 and so runs on every WebGPU and WASM device.
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MODELS = {
    "detect": "LibreYOLO26n",
    "segment": "LibreYOLO26n-seg",
    "pose": "LibreYOLO26n-pose",
    "obb": "LibreYOLO26n-obb",
    "classify": "LibreYOLO26n-cls",
}


def pack_fp16(model: onnx.ModelProto) -> onnx.ModelProto:
    graph, casts = model.graph, []
    for i, tensor in enumerate(graph.initializer):
        if tensor.data_type != TensorProto.FLOAT:
            continue
        values = numpy_helper.to_array(tensor)
        # Leave small constants and large values, such as cell positions, exact
        if values.size < 1024 or np.abs(values).max() > 100:
            continue
        name, packed = tensor.name, f"{tensor.name}_fp16"
        graph.initializer[i].CopyFrom(numpy_helper.from_array(values.astype(np.float16), packed))
        casts.append(helper.make_node("Cast", [packed], [name], name=f"{name}_cast", to=TensorProto.FLOAT))
    nodes = casts + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    return model


def main():
    from libreyolo import LibreYOLO

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tasks", nargs="*", default=list(MODELS), help=f"any of {', '.join(MODELS)}")
    parser.add_argument("--weights", type=Path, default=Path("."), help="folder with (or for) the .pt files")
    parser.add_argument("--out", type=Path, default=Path(__file__).parents[1] / "models")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for task in args.tasks:
        name = MODELS[task]
        with tempfile.TemporaryDirectory() as tmp:
            full = LibreYOLO(str(args.weights / f"{name}.pt"), device="cpu").export(
                format="onnx", output_path=f"{tmp}/{name}.onnx"
            )
            target = args.out / f"{name}.onnx"
            onnx.save(pack_fp16(onnx.load(full)), target)
        print(f"{target}  {target.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
