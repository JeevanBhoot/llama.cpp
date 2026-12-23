from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from .base import LazyTorchTensor, gguf


def index_sqt(path: Path) -> dict[str, Callable[[], Tensor]]:
    with path.open("rb") as f:
        if f.read(8) != b".sqt\x03\x00\x00\x00":
            raise ValueError("Expected squashedtensors version 3")
        size = int.from_bytes(f.read(8), "little")
        if size > min(path.stat().st_size - 16, 128 << 20):
            raise ValueError("Invalid squashedtensors header size")
        header = json.loads(f.read(size))
    if header.pop("__metadata__")["config"]["vision"] is not None:
        raise ValueError("Only text checkpoints are supported")

    tensors: dict[str, Callable[[], Tensor]] = {}

    def add(name: str, entry: dict, shape: tuple[int, ...]):
        dtype = {"BF16": torch.bfloat16, "INT8": torch.int8, "S3D8": torch.uint8}[entry["dtype"]]
        begin, end = entry["data_offsets"]
        if not 0 <= begin <= end <= path.stat().st_size - 16 - size:
            raise ValueError(f"Invalid data range for {name}")
        data = gguf.LocalTensorRange(path, 16 + size + begin, end - begin)
        tensor = gguf.LocalTensor(entry["dtype"], shape, data)
        tensors[name] = lambda: torch.from_numpy(tensor.mmap_bytes()).view(dtype).reshape(shape)

    for name, entry in header.items():
        name = name.replace("text_model.", "model.").replace("model.lm_head.", "lm_head.")
        name = name.replace(".attn.norm.", ".input_layernorm.").replace(".mlp.norm.", ".post_attention_layernorm.")
        name = name.replace(".attn.", ".self_attn.")
        if entry["dtype"] == "S3D8":
            n, k = entry["shape"]
            if k % 16 or entry["table"]["shape"] != [32, 3] or entry["scale"]["shape"] != [n, 1]:
                raise ValueError(f"Invalid S3D8 tensor layout for {name}")
            add(name + ".packed", entry, ((n + 2)//3, k))
            add(name + ".table", entry["table"], (32, 3))
            add(name + ".scale", entry["scale"], (n, 1))
        elif entry["dtype"] == "BF16":
            add(name, entry, tuple(entry["shape"]))
        else:
            raise ValueError(f"Unsupported tensor type for {name}")
    return tensors


def pack_s3d8(master: Tensor, scale: Tensor, table: Tensor, *, fitted: bool) -> Tensor:
    n, k = master.shape
    packed = torch.empty(((n + 2)//3, (k + 15)//16*16), dtype=torch.uint8)
    # Bound the temporary distance matrix for large projections and vocabularies.
    step = max(1, (1 << 20)//packed.shape[1])
    for i in range(0, len(packed), step):
        rows = slice(3*i, 3*(i + step))
        x = master[rows] / torch.where(scale[rows] == 0, 1, scale[rows])
        x = torch.nn.functional.pad(x, (0, -k % 16, 0, -len(x) % 3))
        v = x.reshape(-1, 3, packed.shape[1]).transpose(1, 2).reshape(-1, 3)
        idx = torch.cdist(v.abs().float(), table.float()).argmin(1).byte()
        if fitted and n % 3 and i + step >= len(packed):
            # A reconstructed GPTQ triplet has no saved values for its padding lanes.
            tail = v[-packed.shape[1]:, :n % 3]
            idx[-len(tail):] = torch.cdist(tail.abs().float(), table[:, :n % 3].float()).argmin(1).byte()
        a, b, c = (v < 0).byte().unbind(1)
        packed[i:i + step] = ((idx << 1) | a | (b << 6) | ((a ^ c) << 7)).reshape(-1, packed.shape[1])
    return packed


def take_s3d8(tensors: dict[str, Callable[[], Tensor]], name: str, meta: dict) -> tuple[np.ndarray, tuple[int, int]]:
    def load(suffix: str) -> Tensor:
        return LazyTorchTensor.to_eager(tensors.pop(name + suffix)())

    master = None
    if name + ".master" in tensors:
        fmt = meta["fmt"][name]
        if (fmt["element_format"]["_type"] != "s3d8" or fmt["block_shape"] != [1, None]
                or fmt["scaling"] != "absmax" or fmt["scale_format"]["dtype"] != "bfloat16"):
            raise ValueError(f"Unsupported S3D8 format for {name}")
        master = load(".master")
        n, k = master.shape
        table = load(".centroids")
        if not torch.equal(table, table.to(torch.int8)):
            raise ValueError(f"Non-integer S3D8 centroids for {name}")
        table = table.to(torch.int8)
        if meta["scaling_mode"] == "parameter":
            scale = load(".scale")
        elif meta["scaling_mode"] == "dynamic":
            scale = (master.abs().amax(1, keepdim=True) / 127).clamp_min(torch.finfo(master.dtype).tiny).bfloat16()
        else:
            raise ValueError(f"Unsupported S3D8 scaling mode for {name}")
    else:
        packed, scale, table = load(".packed"), load(".scale"), load(".table")
        n = len(scale)
        if not n or packed.dtype != torch.uint8 or not packed.numel() or packed.numel() % (((n + 2)//3)*16):
            raise ValueError(f"Invalid packed S3D8 data for {name}")
        k = packed.numel() // ((n + 2)//3)

    if (table.shape != (32, 3) or table.dtype != torch.int8 or torch.any(table < 0)
            or scale.shape != (n, 1) or scale.dtype != torch.bfloat16 or not torch.isfinite(scale).all()):
        raise ValueError(f"Invalid S3D8 data for {name}")
    if master is not None:
        packed = pack_s3d8(master, scale, table, fitted=meta["scaling_mode"] == "parameter")
    data = np.concatenate([t.contiguous().view(torch.uint8).numpy().ravel() for t in (table, scale, packed)])
    return data, (n, k)
