# Runs exported ONNX models with ONNX Runtime, each on the inputs of an
# expected.json file, and checks its outputs against the expected ones.
# Usage: python3 run_onnx.py model.onnx expected.json [model.onnx ...]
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


def check(model, expected):
    with open(expected) as f:
        exp = json.load(f)
    name = exp.get("name", model)
    tol = exp.get("tolerance", 1e-5)
    try:
        sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"])
    except Exception as e:
        print(f"{name}: {e}")
        return None
    worst = 0.0
    for run in exp["runs"]:
        feeds = {k: tensor(v) for k, v in run["inputs"].items()}
        got = dict(zip([o.name for o in sess.get_outputs()], sess.run(None, feeds)))
        for out, want in run["outputs"].items():
            w = tensor(want)
            g = got[out]
            if g.shape != w.shape or g.dtype != w.dtype:
                print(f"{name}: {out} is {g.dtype}{g.shape}, want {w.dtype}{w.shape}")
                return None
            if g.dtype.kind != "f":
                if not np.array_equal(g, w):
                    print(f"{name}: {out} is {g}, want {w}")
                    return None
                continue
            d = float(np.max(np.abs(g - w) / (1 + np.abs(w)), initial=0))
            worst = max(worst, d)
            if not d <= tol:
                print(f"{name}: {out} is off by {d}, tolerance {tol}")
                return None
    return worst


def main():
    files = sys.argv[1:]
    worst = [check(m, e) for m, e in zip(files[::2], files[1::2])]
    if None in worst or not worst:
        sys.exit(1)
    print(f"ok, {len(worst)} models, worst relative difference {max(worst):.3g}")


main()
