"""Matched CPU initialization of the four-channel, shared-width benchmark field."""
import hashlib
import json

import torch

from large_field_energy import build_large_field


def reconstruct_initial_field(n_elements, seed, *, channels=4):
    """Reproduce build_large_field at the original pre-optimizer call site."""
    if torch.get_default_dtype() != torch.float32:
        raise ValueError("The original model was initialized with FP32 as the default dtype")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.random.default_generator.manual_seed(seed)
        return build_large_field(n_elements, "shared", channels=channels)


def state_fingerprint(state):
    """Hash sorted keys, dtype, shape and contiguous little-endian tensor values."""
    h = hashlib.sha256()
    for name, value in sorted(state.items()):
        a = value.detach().to("cpu").contiguous().numpy()
        header = json.dumps([name, str(a.dtype), list(a.shape)], separators=(",", ":")).encode()
        h.update(len(header).to_bytes(8, "little"))
        h.update(header)
        h.update(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes(order="C"))
    return h.hexdigest()
