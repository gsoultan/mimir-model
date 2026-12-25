# Copyright (c) 2026 Gembit Soultan Shirazi
# SPDX-License-Identifier: Apache-2.0
#
# This file is part of mim, created and owned by Gembit Soultan Shirazi.
# It is licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License in the LICENSE file at the root
# of this repository or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.

"""Writes testdata/onnx/cases.json: one small ONNX model for each operator
and variant the importer takes, with an input and what onnxruntime computes
from it, and models that it must refuse (without outputs).

    pip install onnx onnxruntime numpy
    python tools/gen_onnx_cases.py
"""

import base64
import json
import os

import numpy as np
import onnx
import onnxruntime
from onnx import TensorProto, helper, numpy_helper

rng = np.random.default_rng(7)
cases = []


def b64(b):
    return base64.b64encode(b).decode()


def case(name, nodes, x, inits=(), opset=13, refused=False, shape=None, out="y", decl=None, y=None):
    x = np.asarray(x, np.float32)
    tensors = [
        t if isinstance(t, TensorProto) else numpy_helper.from_array(np.asarray(v, d), t)
        for t, v, d in ((i, None, None) if isinstance(i, TensorProto) else i for i in inits)
    ]
    g = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("x", decl or TensorProto.FLOAT, shape or x.shape)],
        [helper.make_tensor_value_info(out, TensorProto.FLOAT, None)],
        tensors,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)], producer_name="cases")
    m.ir_version = 8
    b = m.SerializeToString()
    c = {"name": name, "model": b64(b)}
    if not refused:
        if y is None:
            s = onnxruntime.InferenceSession(b, providers=["CPUExecutionProvider"])
            y = s.run([out], {"x": x})[0]
        c["input"] = {"shape": list(x.shape), "data": b64(x.tobytes())}
        c["output"] = {"shape": list(y.shape), "data": b64(y.astype(np.float32).tobytes())}
    cases.append(c)


def f(name, *shape):
    return (name, rng.normal(size=shape), np.float32)


def i64(name, *v):
    return (name, v, np.int64)


def node(op, *inputs, out="y", **attrs):
    return helper.make_node(op, list(inputs), [out], **attrs)


def x(*shape):
    return rng.normal(size=shape)


def main():
    img = x(2, 4, 9, 7)
    for op in ["Relu", "Sigmoid", "Tanh", "Identity"]:
        case(op, [node(op, "x")], x(2, 3))
    case("Relu of a scalar", [node("Relu", "x")], x())
    case("a free batch", [node("Relu", "x")], x(2, 3), shape=["batch", 3])
    case("two free sizes", [node("Relu", "x")], x(2, 3), shape=[None, "n"])
    case("Clip", [node("Clip", "x", "lo", "hi")], x(3, 4), [("lo", -0.5, np.float32), ("hi", 0.25, np.float32)])
    case("Clip below", [node("Clip", "x", "lo")], x(3, 4), [("lo", -0.5, np.float32)])
    case("Clip above", [node("Clip", "x", "", "hi")], x(3, 4), [("hi", 0.5, np.float32)])
    case("Clip not at all", [node("Clip", "x")], x(3, 4))
    case("Clip by attributes", [node("Clip", "x", min=-0.1, max=0.6)], x(3, 4), opset=10)
    case("Clip by an attribute", [node("Clip", "x", max=0.1)], x(3, 4), opset=7)
    for op in ["Add", "Sub", "Mul", "Div"]:
        case(op, [node(op, "x", "b")], x(2, 3), [f("b", 2, 3)])
        case(op + ", broadcast", [node(op, "b", "x")], x(3, 1), [f("b", 2, 1, 4)])
    case("Add to itself", [node("Add", "x", "x")], x(2, 2))
    case("Add a free batch", [node("Add", "x", "b")], x(3, 2), [f("b", 1, 2)], shape=["n", 2])
    case("Constant", [node("Constant", out="c", value=numpy_helper.from_array(np.float32([1, 2, 3]))),
                      node("Mul", "x", "c")], x(2, 3))
    # The importer rounds doubles to f32, where onnxruntime refuses to mix them.
    one = np.float32([1, 1])
    for raw in [True, False]:
        b = numpy_helper.from_array(np.float64([0.1, 0.2]), "b")
        if not raw:
            b = helper.make_tensor("b", TensorProto.DOUBLE, [2], [0.1, 0.2])
        case(f"doubles, raw {raw}", [node("Add", "x", "b")], one, [b], y=one + np.float32([0.1, 0.2]))
    case("floats not raw", [node("Add", "x", "b")], x(2, 2), [helper.make_tensor("b", TensorProto.FLOAT, [2], [0.5, 3])])
    conv = f("w", 6, 4, 3, 2)
    case("Conv", [node("Conv", "x", "w")], img, [conv])
    case("Conv with everything", [node("Conv", "x", "w", "b", group=2, strides=[2, 1], dilations=[1, 2],
                                       pads=[1, 0, 2, 1], kernel_shape=[3, 2])],
         img, [f("w", 6, 2, 3, 2), f("b", 6)], shape=["n", 4, 9, 7])
    for pad in ["SAME_UPPER", "SAME_LOWER", "VALID"]:
        case("Conv " + pad, [node("Conv", "x", "w", auto_pad=pad, strides=[2, 2])], img, [conv])
        case("MaxPool " + pad, [node("MaxPool", "x", auto_pad=pad, kernel_shape=[2, 3], strides=[2, 2])], img)
    case("depthwise Conv", [node("Conv", "x", "w", group=4)], img, [f("w", 4, 1, 3, 3)])
    stats = [f("s", 4), f("b", 4), f("m", 4), ("v", rng.uniform(0.1, 2, 4), np.float32)]
    bn = lambda **a: node("BatchNormalization", "x", "s", "b", "m", "v", **a)
    case("BatchNormalization", [bn()], img, stats)
    case("BatchNormalization, epsilon", [bn(epsilon=0.01, momentum=0.8, name="bn1")], x(3, 4), stats, opset=15)
    case("MaxPool", [node("MaxPool", "x", kernel_shape=[2, 2], strides=[2, 2])], img)
    case("MaxPool, dilated", [node("MaxPool", "x", kernel_shape=[3, 2], dilations=[2, 3], pads=[1, 0, 0, 1])], img)
    case("MaxPool, ceil", [node("MaxPool", "x", kernel_shape=[3, 3], strides=[2, 2], ceil_mode=1)], img)
    case("AveragePool", [node("AveragePool", "x", kernel_shape=[3, 2], strides=[1, 2])], img)
    case("AveragePool, padded", [node("AveragePool", "x", kernel_shape=[3, 3], strides=[2, 1], pads=[1, 1, 2, 0])], img)
    case("AveragePool, counting pads", [node("AveragePool", "x", kernel_shape=[3, 3], pads=[1, 1, 1, 1],
                                             count_include_pad=1, name="p")], img)
    for op in ["GlobalAveragePool", "GlobalMaxPool"]:
        case(op, [node(op, "x")], img)
        case(op + " of 1-D", [node(op, "x")], x(2, 3, 5))
    a = x(3, 4)
    case("Gemm", [node("Gemm", "x", "w", "c", transB=1)], a, [f("w", 5, 4), f("c", 5)])
    case("Gemm, weight to turn", [node("Gemm", "x", "w", "c")], a, [f("w", 4, 5), f("c", 5)])
    case("Gemm, two of a weight", [node("Gemm", "x", "w", out="a"), node("Gemm", "x", "w", out="b"),
                                   node("Add", "a", "b")], a, [f("w", 4, 5)])
    case("Gemm, a name in use", [node("Gemm", "x", "w", "w.T")], a, [f("w", 4, 5), f("w.T", 5)])
    case("Gemm, scaled", [node("Gemm", "x", "w", "c", alpha=0.5, beta=2.0, transA=1, transB=1)], a, [f("w", 5, 3), f("c", 1, 5)])
    case("Gemm, alpha", [node("Gemm", "x", "w", alpha=0.5)], a, [f("w", 4, 2)])
    case("Gemm, beta", [node("Gemm", "x", "w", "c", beta=0.25)], a, [f("w", 4, 2), f("c", 3, 1)])
    case("Gemm of two inputs", [node("Relu", "x", out="b"), node("Gemm", "x", "b", transA=1)], a)
    case("MatMul", [node("MatMul", "x", "w")], a, [f("w", 4, 2)])
    case("MatMul, batches", [node("MatMul", "x", "w")], x(2, 1, 3, 4), [f("w", 5, 4, 2)])
    case("MatMul, free batch", [node("MatMul", "x", "w")], x(2, 3, 4), [f("w", 4, 2)], shape=["n", 3, 4])
    for ax in [0, 1, 2, -1, 4]:
        case(f"Flatten from {ax}", [node("Flatten", "x", axis=ax)], img)
    case("Flatten, free batch", [node("Flatten", "x")], img, shape=["n", 4, 9, 7])
    case("Reshape", [node("Reshape", "x", "s")], x(2, 6), [i64("s", 3, 4)])
    case("Reshape, inferred", [node("Reshape", "x", "s")], x(2, 6), [i64("s", 0, 3, -1)])
    case("Reshape, free batch", [node("Reshape", "x", "s")], x(2, 6), [i64("s", -1, 3, 2)], shape=["n", 6])
    case("Reshape, copied batch", [node("Reshape", "x", "s")], x(2, 6), [i64("s", 0, -1, 2)], shape=["n", 6])
    case("Reshape, by a list", [node("Reshape", "x", "s")], x(2, 6), [helper.make_tensor("s", TensorProto.INT64, [1], [-1])])
    case("Transpose", [node("Transpose", "x")], x(2, 3, 4))
    case("Transpose, perm", [node("Transpose", "x", perm=[1, 2, 0])], x(2, 3, 4))
    case("Concat", [node("Concat", "x", "b", "x", axis=1)], x(2, 3), [f("b", 2, 1)])
    case("Concat of one", [node("Concat", "x", axis=0)], x(2, 3))
    case("Concat of empties", [node("Concat", "b", "x", axis=-1)], x(2, 3), [f("b", 2, 0)])
    case("Softmax", [node("Softmax", "x")], x(2, 3, 4))
    case("Softmax over an axis", [node("Softmax", "x", axis=1)], x(2, 3, 4))
    case("Softmax, old", [node("Softmax", "x", axis=2)], x(2, 3, 4), opset=11)
    case("Dropout", [node("Dropout", "x", ratio=0.5)], x(2, 3), opset=11)
    case("Dropout, not training", [node("Dropout", "x", "r", "t")], x(2, 3), [("r", 0.5, np.float32), ("t", False, bool)])
    case("the newest opset", [node("Relu", "x")], x(2), opset=22)

    no = lambda name, *a, **k: case(name, *a, refused=True, **k)
    no("an operator", [node("LSTM", "x")], a)
    no("an old opset", [node("Relu", "x")], a, opset=6)
    no("a new opset", [node("Relu", "x")], a, opset=23)
    no("an undefined input", [node("Relu", "z")], a)
    no("an attribute", [node("Relu", "x", alpha=1.0)], a)
    no("a missing output", [node("Relu", "x")], a, out="q")
    no("an input as output", [node("Relu", "x")], a, out="x")
    no("a domain", [node("Relu", "x", domain="com.microsoft")], a)
    no("an integer input", [node("Relu", "x")], a, decl=TensorProto.INT64)
    no("no broadcast", [node("Add", "x", "b")], a, [f("b", 5)])
    no("a name twice", [node("Relu", "x"), node("Relu", "x")], a)
    no("a graph attribute", [node("Relu", "x", g=helper.make_graph([], "g", [], []))], a)
    no("dims without data", [node("Add", "x", "b")], a, [TensorProto(name="b", data_type=1, dims=[1 << 40])])
    no("cut data", [node("Add", "x", "b")], a, [TensorProto(name="b", data_type=1, dims=[4], raw_data=b"\0" * 15)])
    no("a large kernel", [node("MaxPool", "x", kernel_shape=[1 << 20, 1 << 20])], x(1, 1, 2, 2), shape=[1, 1, 1 << 20, 1 << 20])
    no("a large average", [node("AveragePool", "x", kernel_shape=[1, 1], pads=[1] * 4)], x(1, 1, 2, 2), shape=[1, 1, 1 << 20, 1 << 20])
    no("a window of padding", [node("AveragePool", "x", kernel_shape=[1, 1], pads=[1] * 4)], img)
    no("a partial window", [node("MaxPool", "x", kernel_shape=[2, 2], strides=[2, 2], ceil_mode=1)], img)
    no("a kernel beyond the input", [node("MaxPool", "x", kernel_shape=[20, 2])], img)
    no("unlike kernels", [node("Conv", "x", "w", kernel_shape=[2, 2])], img, [conv])
    no("groups", [node("Conv", "x", "w", group=3)], img, [conv])
    no("training", [bn(training_mode=1)], img, stats, opset=15)
    no("statistics of other channels", [bn()], x(2, 3), stats)
    no("Dropout in training", [node("Dropout", "x", "r", "t")], a, [("r", 0.5, np.float32), ("t", True, bool)])
    no("a vector product", [node("MatMul", "x", "w")], a, [f("w", 4)])
    no("a product that does not fit", [node("MatMul", "x", "w")], a, [f("w", 3, 2)])
    no("a shape that does not fit", [node("Reshape", "x", "s")], a, [i64("s", 5, 2)])
    no("two inferred sizes", [node("Reshape", "x", "s")], a, [i64("s", -1, -1)])
    no("a computed shape", [node("Relu", "x", out="s"), node("Reshape", "x", "s")], a)
    no("Flatten of two free sizes", [node("Flatten", "x", axis=2)], x(2, 2, 2), shape=["a", "b", 2])
    no("a bad permutation", [node("Transpose", "x", perm=[0, 0])], a)
    no("Concat along a free axis", [node("Concat", "x", "x", axis=0)], a, shape=["n", 4])
    no("Concat of unlike shapes", [node("Concat", "x", "b", axis=0)], a, [f("b", 2, 3)])
    no("Softmax, old, inside", [node("Softmax", "x")], x(2, 3, 4), opset=11)

    path = os.path.join(os.path.dirname(__file__), "..", "testdata", "onnx", "cases.json")
    with open(path, "w") as out:
        out.write("[\n" + ",\n".join(json.dumps(c) for c in cases) + "\n]\n")
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
