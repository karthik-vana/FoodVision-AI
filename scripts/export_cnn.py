"""Convert the three trusted Keras checkpoints for CPU inference without TensorFlow.

The ONNX graphs preserve the original softmax and expose pooled visual features
for transfer learning. Only the Conv and Dense kernels use int8 storage.
"""

import hashlib
import json

import h5py
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from config import ARTIFACTS, FOODS, ROOT
from scripts.fetch import verify


def export(key):
    path, digest = ARTIFACTS[key]
    verify(ROOT / path, digest)
    nodes, constants = [], []

    def const(name, data):
        constants.append(numpy_helper.from_array(np.asarray(data), name=name))
        return name

    def op(kind, inputs, name, **params):
        nodes.append(helper.make_node(kind, inputs, [name], name=name, **params))
        return name

    def kernel(name, data):
        # Store one scale per output. Restore floating point before arithmetic.
        scale = np.maximum(np.abs(data).max(axis=tuple(range(1, data.ndim))) / 127, 1e-10)
        quantized = np.rint(data / scale.reshape([-1] + [1] * (data.ndim - 1))).astype("int8")
        return op(
            "DequantizeLinear",
            [
                const(name + "_quantized", quantized),
                const(name + "_scale", scale),
                const(name + "_zero", np.zeros_like(scale, dtype=np.int8)),
            ],
            name + "_weight",
            axis=0,
        )

    with h5py.File(ROOT / path, "r") as file:
        layers = json.loads(file.attrs["model_config"])["config"]["layers"]
        last = "pixels"
        outputs = {}
        channels = 3
        for layer in layers:
            cfg = layer["config"]
            kind = layer["class_name"]
            name = cfg["name"]
            if kind == "InputLayer":
                outputs[name] = last
                continue
            args = layer.get("inbound_nodes")
            sources = [last]
            if args:
                data = args[0]["args"]
                sources = [
                    outputs[t["config"]["keras_history"][0]]
                    for t in (data[0] if kind == "Add" else data)
                ]
            block = file["model_weights"][name]
            arrays = [np.array(block[k]) for k in block.attrs["weight_names"]]
            act = cfg.get("activation", "linear")
            ident = name + "_raw" if act != "linear" and kind != "Activation" else name
            if kind in ("Conv2D", "Dense"):
                w, b = arrays
                w = w.transpose(3, 2, 0, 1) if kind == "Conv2D" else w.T
                inputs = [*sources, kernel(name, w), const(name + "_bias", b)]
                if kind == "Conv2D":
                    channels = len(b)
                    last = op(
                        "Conv",
                        inputs,
                        ident,
                        strides=cfg["strides"],
                        auto_pad="SAME_UPPER" if cfg["padding"] == "same" else "VALID",
                    )
                else:
                    last = op("Gemm", inputs, ident, transB=1)
            elif kind == "BatchNormalization":
                last = op(
                    "BatchNormalization",
                    sources + [const(name + str(i), v) for i, v in enumerate(arrays)],
                    ident,
                    epsilon=cfg["epsilon"],
                )
            elif kind == "MaxPooling2D":
                last = op(
                    "MaxPool",
                    sources,
                    ident,
                    kernel_shape=cfg["pool_size"],
                    strides=cfg["strides"],
                    auto_pad="SAME_UPPER" if cfg["padding"] == "same" else "VALID",
                )
            elif kind == "ZeroPadding2D":
                (top, bottom), (left, right) = cfg["padding"]
                pads = const(name + "_size", np.int64([0, 0, top, left, 0, 0, bottom, right]))
                last = op("Pad", sources + [pads], ident)
            elif kind == "Flatten":
                # Keras flattens NHWC. Feeding NCHW directly would scramble dense inputs.
                pool = op("GlobalAveragePool", sources, "gap")
                op("Flatten", [pool], "features")
                transposed = op("Transpose", sources, "nhwc", perm=[0, 2, 3, 1])
                last = op("Flatten", [transposed], ident)
            elif kind == "Add":
                last = op("Add", sources, ident)
            elif kind == "Activation":
                last = sources[0]
            else:
                raise ValueError(kind)
            if act == "relu":
                last = op("Relu", [last], name)
            elif act == "softmax":
                last = op("Softmax", [last], name, axis=1)
            elif act != "linear":
                raise ValueError(act)
            outputs[name] = last

    def info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    graph = helper.make_graph(
        nodes,
        key,
        [info("pixels", [1, 3, 256, 256])],
        [info(last, [1, len(FOODS)]), info("features", [1, channels])],
        constants,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    dest = ROOT / "data" / "cnn" / f"{key}.onnx"
    dest.parent.mkdir(exist_ok=True)
    dest.write_bytes(model.SerializeToString(deterministic=True))
    print(key, hashlib.sha256(dest.read_bytes()).hexdigest(), dest.stat().st_size, flush=True)


if __name__ == "__main__":
    for model_name in ("custom_cnn", "vgg16", "resnet"):
        export(model_name)
