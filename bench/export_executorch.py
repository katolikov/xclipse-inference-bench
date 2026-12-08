"""Export the benchmark models to ExecuTorch .pte files.

Reads <models>/<name>/state.pt (written by export_base.py) and writes:
  et_vulkan_fp32.pte  Vulkan delegate, default precision
  et_vulkan_fp16.pte  Vulkan delegate, force_fp16
  et_xnnpack.pte      XNNPACK delegate (CPU reference)
For each file prints how many graph nodes were delegated and which operators were not.

Usage: python export_executorch.py <models_dir> [model ...]
"""
import sys
import pathlib
import numpy as np
import torch

from executorch.backends.vulkan.partitioner.vulkan_partitioner import VulkanPartitioner
from executorch.backends.xnnpack.partition.xnnpack_partitioner import XnnpackPartitioner
from executorch.devtools.backend_debug import get_delegation_info
from executorch.exir import to_edge_transform_and_lower

from models_def import MODELS, build_from_state


def lower(model, x, partitioner, path):
    ep = torch.export.export(model, (x,))
    edge = to_edge_transform_and_lower(ep, partitioner=[partitioner])
    info = get_delegation_info(edge.exported_program().graph_module)
    left = {}
    df = info.get_operator_delegation_dataframe()
    for _, row in df.iterrows():
        if row["occurrences_in_non_delegated_graphs"] and row["op_type"] != "Total":
            left[row["op_type"]] = int(row["occurrences_in_non_delegated_graphs"])
    prog = edge.to_executorch()
    path.write_bytes(prog.buffer)
    return info.num_delegated_subgraphs, info.num_delegated_nodes, info.num_non_delegated_nodes, left


def main():
    root = pathlib.Path(sys.argv[1])
    for name in sys.argv[2:] or list(MODELS):
        d = root / name
        model, shape = build_from_state(name, d / "state.pt")
        x = torch.from_numpy(np.load(d / "input.npy"))
        ref = np.load(d / "ref.npy")
        with torch.no_grad():
            assert np.abs(model(x).numpy() - ref).max() < 1e-3, "weights do not reproduce the reference"
        variants = {
            "et_vulkan_fp32.pte": VulkanPartitioner({}),
            "et_vulkan_fp16.pte": VulkanPartitioner({"force_fp16": True}),
            "et_xnnpack.pte": XnnpackPartitioner(),
        }
        for fname, part in variants.items():
            try:
                subgraphs, deleg, non_deleg, left = lower(model, x, part, d / fname)
                print(f"{name}/{fname}: subgraphs={subgraphs} delegated_nodes={deleg} "
                      f"non_delegated_nodes={non_deleg} not_delegated_ops={left} "
                      f"size={(d / fname).stat().st_size / 1e6:.1f}MB")
            except Exception as e:  # report and continue with the other variants
                print(f"{name}/{fname}: EXPORT FAILED: {type(e).__name__}: {str(e)[:300]}")


if __name__ == "__main__":
    main()
