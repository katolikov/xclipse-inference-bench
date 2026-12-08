"""Export the benchmark models to LiteRT .tflite with litert-torch (PyTorch -> TFLite, no ONNX).

Reads <models>/<name>/state.pt and writes model.tflite with NHWC input (and NHWC output for
image-to-image models), which is the layout the GPU delegates expect. The converted model is
run with the host LiteRT interpreter and compared with the PyTorch reference.

Usage: python export_litert.py <models_dir> [model ...]
"""
import sys
import pathlib
import numpy as np
import torch
import litert_torch

from models_def import MODELS, build_from_state


def main():
    root = pathlib.Path(sys.argv[1])
    for name in sys.argv[2:] or list(MODELS):
        d = root / name
        model, shape = build_from_state(name, d / "state.pt")
        x = torch.from_numpy(np.load(d / "input.npy"))
        ref = np.load(d / "ref.npy")
        image_out = ref.ndim == 4
        try:
            nhwc = litert_torch.to_channel_last_io(model, args=[0], outputs=[0] if image_out else None)
            x_nhwc = x.permute(0, 2, 3, 1).contiguous()
            edge = litert_torch.convert(nhwc, (x_nhwc,))
            edge.export(str(d / "model.tflite"))
            out = np.asarray(edge(x_nhwc))
            if image_out:
                out = out.transpose(0, 3, 1, 2)
            x_nhwc.numpy().tofile(d / "input_nhwc.bin")
            err = float(np.abs(out - ref).max())
            print(f"{name}: model.tflite size={(d / 'model.tflite').stat().st_size / 1e6:.1f}MB "
                  f"host_vs_torch_maxabs={err:.2e}")
        except Exception as e:
            print(f"{name}: EXPORT FAILED: {type(e).__name__}: {str(e)[:400]}")


if __name__ == "__main__":
    main()
