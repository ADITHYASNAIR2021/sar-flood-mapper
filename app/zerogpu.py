"""Runs the photo model on a Hugging Face ZeroGPU Space (free shared GPU). Not used anywhere else.

``demo.py`` imports this file only when the host sets SPACES_ZERO_GPU. ``optical_gpu.pt`` is the network of
``optical.onnx`` as TorchScript in full precision; ``scripts/36_publish_space.py`` makes it and checks it against the ONNX file.
If no GPU is free or the visitor's daily GPU time is used up, the ONNX model runs on the processor instead.
"""
from __future__ import annotations

from copy import copy

import spaces  # must come before torch
import numpy as np
import torch
from floodmap import MODEL_DIR, FloodMapper

GPU_MODEL = MODEL_DIR / "optical_gpu.pt"


@spaces.GPU(duration=10)
def optical_logits(x: np.ndarray) -> np.ndarray:
    """(1, 6, 512, 512) normalised bands -> (1, 1, 512, 512) logits."""
    net = torch.jit.load(str(GPU_MODEL), map_location="cuda").eval()
    with torch.inference_mode():
        return net(torch.from_numpy(x).to("cuda")).cpu().numpy()


def with_gpu(mapper: FloodMapper) -> FloodMapper:
    """A copy of ``mapper`` (same loaded models) that runs the photo model on the GPU, or else on the processor."""
    on_cpu = mapper.optical_logits

    def run(x: np.ndarray) -> np.ndarray:
        try:
            z = optical_logits(x)
            print("photo model: GPU", flush=True)
            return z
        except Exception as e:  # noqa: BLE001 - queue full, quota used up, GPU error: the map must still be made
            print(f"photo model: processor ({type(e).__name__}: {str(e)[:200]})", flush=True)
            return on_cpu(x)

    gpu_mapper = copy(mapper)
    gpu_mapper.optical_logits = run  # type: ignore[method-assign]
    return gpu_mapper
