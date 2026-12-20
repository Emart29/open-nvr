"""Simplify an exported ONNX (onnxsim) and prove it still gives the same output.

    python onnx_simplify.py <in.onnx> <out.onnx>

torch.onnx.export leaves Shape/Gather/Concat chains for the reshapes in the
YOLOX head; tools that cut the graph (a head split before quantisation) trip
on them. onnxsim folds them into constants. The simplified graph is then run
next to the original on the same random input in ONNX Runtime (CPU), and the
script fails if any Shape node is left or the outputs differ by more than
1e-4. Prints one JSON line: node counts before and after, the max difference.
"""
import json
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnxsim import simplify


def run(path: str, x: np.ndarray) -> np.ndarray:
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return s.run(None, {s.get_inputs()[0].name: x})[0]


def main() -> int:
    src, dst = sys.argv[1:3]
    m = onnx.load(src)
    sm, ok = simplify(m)
    if not ok:
        print("onnxsim could not validate the simplified model", file=sys.stderr)
        return 1
    onnx.checker.check_model(sm)
    onnx.save(sm, dst)
    shapes = [n.name for n in sm.graph.node if n.op_type == "Shape"]
    dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    x = np.random.default_rng(0).uniform(0, 255, dims).astype(np.float32)
    a, b = run(src, x), run(dst, x)
    diff = float(np.abs(a - b).max())
    print(json.dumps({"in": src, "out": dst, "nodes_before": len(m.graph.node),
                      "nodes_after": len(sm.graph.node), "shape_nodes_left": len(shapes),
                      "output": list(b.shape), "max_abs_diff": diff}))
    if shapes or a.shape != b.shape or diff > 1e-4:
        print("simplified model differs from the original", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
