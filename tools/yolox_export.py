"""YOLOX checkpoint -> plain ONNX: the standard head, no decode in the graph.

    python yolox_export.py <exp.py> <ckpt.pth> <out.onnx> [opset]

The steps of YOLOX's tools/export_onnx.py (SiLU swapped for its export
form, decode_in_inference off, batch 1, input "images", output "output"),
with torch.onnx.export: the private torch.onnx._export it calls is gone
from current PyTorch. Output (1, N, 5 + classes): per anchor the raw box
(x, y, log w, log h on the 8/16/32 grids), objectness and class scores
after sigmoid. Input: BGR, 0-255, padded at the bottom right with 114.
"""
import sys

import onnx
import torch
from torch import nn
from yolox.exp import get_exp
from yolox.models.network_blocks import SiLU
from yolox.utils import replace_module


def main() -> int:
    exp_file, ckpt_file, out = sys.argv[1:4]
    opset = int(sys.argv[4]) if len(sys.argv) > 4 else 11
    exp = get_exp(exp_file, None)
    model = exp.get_model()
    ckpt = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt.get("model", ckpt))
    model.eval()
    model = replace_module(model, nn.SiLU, SiLU)
    model.head.decode_in_inference = False
    dummy = torch.zeros(1, 3, *exp.test_size)
    with torch.no_grad():
        torch.onnx.export(model, dummy, out, input_names=["images"], output_names=["output"],
                          opset_version=opset, dynamo=False)
    m = onnx.load(out)
    onnx.checker.check_model(m)
    dims = lambda v: [d.dim_value for d in v.type.tensor_type.shape.dim]
    print(f"{out}: input {dims(m.graph.input[0])}, output {dims(m.graph.output[0])}, opset {opset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
