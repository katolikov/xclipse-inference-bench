"""Export every benchmark model once from PyTorch.

For each model writes into <out>/<name>/:
  state.pt        weights (reloaded by the ExecuTorch and LiteRT exporters)
  input.npy/.bin  the fixed input tensor (NCHW float32)
  ref.npy         PyTorch FP32 output: the golden reference for every backend
  model.onnx      ONNX opset 17 (legacy exporter), checked against ref with ONNX Runtime
  model.pt        TorchScript trace (pnnx input for ncnn)
and a summary line with MACs, parameter count and output value range.

Usage: python export_base.py <out_dir> [model ...]
"""
import sys
import pathlib
import numpy as np
import torch
import onnx
import onnxruntime as ort

from models_def import MODELS, build, make_input


def count_macs(model, x):
    macs = 0

    def hook(m, i, o):
        nonlocal macs
        if isinstance(m, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
            k = m.kernel_size[0] * m.kernel_size[1] * m.in_channels * m.out_channels // m.groups
            px = o.shape[2] * o.shape[3] if isinstance(m, torch.nn.Conv2d) else i[0].shape[2] * i[0].shape[3]
            macs += k * px
        elif isinstance(m, torch.nn.Linear):
            macs += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in model.modules()]
    with torch.no_grad():
        model(x)
    for h in hs:
        h.remove()
    return macs


def main():
    out = pathlib.Path(sys.argv[1])
    names = sys.argv[2:] or list(MODELS)
    for name in names:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        model, shape = build(name)
        x = make_input(shape)
        with torch.no_grad():
            ref = model(x).numpy()
        torch.save(model.state_dict(), d / "state.pt")
        np.save(d / "input.npy", x.numpy())
        x.numpy().tofile(d / "input.bin")
        np.save(d / "ref.npy", ref)

        torch.onnx.export(model, x, str(d / "model.onnx"), opset_version=17, dynamo=False,
                          input_names=["input"], output_names=["output"], do_constant_folding=True)
        onnx.checker.check_model(onnx.load(str(d / "model.onnx")))
        sess = ort.InferenceSession(str(d / "model.onnx"), providers=["CPUExecutionProvider"])
        o = sess.run(None, {"input": x.numpy()})[0]
        err = float(np.abs(o - ref).max())

        torch.jit.trace(model, x).save(str(d / "model.pt"))

        macs = count_macs(model, x)
        params = sum(p.numel() for p in model.parameters())
        ops = sorted({n.op_type for n in onnx.load(str(d / "model.onnx")).graph.node})
        print(f"{name}: in={tuple(shape)} out={ref.shape} MACs={macs / 1e9:.2f}G params={params / 1e6:.2f}M "
              f"ref[min,max,std]=[{ref.min():.3f},{ref.max():.3f},{ref.std():.3f}] onnx_vs_torch_maxabs={err:.2e}")
        print(f"   onnx ops: {' '.join(ops)}")


if __name__ == "__main__":
    main()
