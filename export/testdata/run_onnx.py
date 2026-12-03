# Runs an exported ONNX model with ONNX Runtime on the inputs of an
# expected.json file and checks its outputs against the expected ones.
# Usage: python3 run_onnx.py model.onnx expected.json
# Exit status 0: every output within tolerance; 1: a mismatch; 3: ONNX
# Runtime or NumPy is not installed.
import base64
import json
import sys

try:
    import numpy as np
    import onnxruntime as ort
except ImportError as e:
    print(e)
    sys.exit(3)


def tensor(t):
    dt = np.dtype(t.get("dtype", "float32"))
    return np.frombuffer(base64.b64decode(t["data"]), dtype=dt).reshape(t["shape"])


def main():
    model, expected = sys.argv[1], sys.argv[2]
    with open(expected) as f:
        exp = json.load(f)
    tol = exp.get("tolerance", 1e-5)
    sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    worst = 0.0
    for run in exp["runs"]:
        feeds = {k: tensor(v) for k, v in run["inputs"].items()}
        got = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))
        for name, want in run["outputs"].items():
            w = tensor(want)
            g = got[name]
            if g.shape != w.shape:
                print(f"{name}: shape {g.shape}, want {w.shape}")
                sys.exit(1)
            d = float(np.max(np.abs(g - w) / (1 + np.abs(w))))
            worst = max(worst, d)
            if d > tol:
                print(f"{name}: off by {d}, tolerance {tol}")
                sys.exit(1)
    print(f"ok, worst relative difference {worst:.3g}")


main()
