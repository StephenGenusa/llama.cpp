#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lossless offline repacker from a .fitq file/folder to a FITQ GGUF for llama.cpp."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import re
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

if "NO_LOCAL_GGUF" not in os.environ:
    sys.path.insert(1, str(Path(__file__).parent / "gguf-py"))
import gguf

from conversion import (
    ModelBase,
    ModelType,
    get_model_architecture,
    get_model_class,
    logger,
)

FITQ_MAGIC = 0x51544946  # "FITQ"
FITQ_FLAG_ROT_OUT = 1
FITQ_FLAG_ROT_IN = 2
FITQ_FLAG_SROW_F32 = 4
FITQ_FLAG_A8_BLK = 8

FITQ_CODE_MAP = {
    # FITQ v1 (0..7)
    "t2": 0,
    "t2p5": 1,
    "t3": 2,
    "t3p5": 3,
    "t4": 4,
    "t5": 5,
    "t6": 6,
    "plain8": 7,
    # FITQ 2.0 (8..22)
    "fq0p5": 8,
    "fq0p75": 9,
    "fq1": 10,
    "fq1p25": 11,
    "fq1p5": 12,
    "fq1p75": 13,
    "fq2": 14,
    "fq2p5": 15,
    "fq3": 16,
    "fq3p5": 17,
    "fq4": 18,
    "fq4p5": 19,
    "fq5": 20,
    "fq5p5": 21,
    "fq6": 22,
}
FITQ_V1_CODES = {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}
FITQ_V2_CODES = {
    "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75",
    "fq2", "fq2p5", "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
}
FITQ_TILE_BYTES = {
    0: 64, 1: 80, 2: 96, 3: 112, 4: 128, 5: 160, 6: 192, 7: 256,
    8: 16, 9: 24, 10: 32, 11: 40, 12: 48, 13: 56, 14: 64, 15: 80,
    16: 96, 17: 112, 18: 128, 19: 144, 20: 160, 21: 176, 22: 192,
}
FITQ_CENTRE = {
    0: 126.35546875, 1: 126.35546875, 2: 126.35546875, 3: 21.0,
    4: 28.5, 5: 114.5, 6: 112.5, 7: 128.0,
    8: 1.5, 9: 1.0, 10: 7.5, 11: 15.0, 12: 15.0, 13: 15.0,
    14: 22.5, 15: 22.5, 16: 19.0, 17: 21.0, 18: 28.5, 19: 28.5,
    20: 114.5, 21: 97.5, 22: 120.0,
}
FITQ_MAT_QTYPE = {
    0: gguf.GGMLQuantizationType.FTQ_T2,
    1: gguf.GGMLQuantizationType.FTQ_T2P5,
    2: gguf.GGMLQuantizationType.FTQ_T3,
    3: gguf.GGMLQuantizationType.FTQ_T3P5,
    4: gguf.GGMLQuantizationType.FTQ_T4,
    5: gguf.GGMLQuantizationType.FTQ_T5,
    6: gguf.GGMLQuantizationType.FTQ_T6,
    7: gguf.GGMLQuantizationType.FTQ_PLAIN8,
    8: gguf.GGMLQuantizationType.FTQ_FQ0P5,
    9: gguf.GGMLQuantizationType.FTQ_FQ0P75,
    10: gguf.GGMLQuantizationType.FTQ_FQ1,
    11: gguf.GGMLQuantizationType.FTQ_FQ1P25,
    12: gguf.GGMLQuantizationType.FTQ_FQ1P5,
    13: gguf.GGMLQuantizationType.FTQ_FQ1P75,
    14: gguf.GGMLQuantizationType.FTQ_FQ2,
    15: gguf.GGMLQuantizationType.FTQ_FQ2P5,
    16: gguf.GGMLQuantizationType.FTQ_FQ3,
    17: gguf.GGMLQuantizationType.FTQ_FQ3P5,
    18: gguf.GGMLQuantizationType.FTQ_FQ4,
    19: gguf.GGMLQuantizationType.FTQ_FQ4P5,
    20: gguf.GGMLQuantizationType.FTQ_FQ5,
    21: gguf.GGMLQuantizationType.FTQ_FQ5P5,
    22: gguf.GGMLQuantizationType.FTQ_FQ6,
}
SAFETENSORS_DTYPE = {
    "F32": (np.float32, torch.float32),
    "F16": (np.float16, torch.float16),
    "BF16": (np.uint16, torch.bfloat16),
    "F64": (np.float64, torch.float64),
    "I8": (np.int8, torch.int8),
    "U8": (np.uint8, torch.uint8),
    "I16": (np.int16, torch.int16),
    "U16": (np.uint16, torch.int32),
    "I32": (np.int32, torch.int32),
    "U32": (np.uint32, torch.int64),
    "I64": (np.int64, torch.int64),
    "U64": (np.uint64, torch.int64),
    "BOOL": (np.bool_, torch.bool),
}


class _SafetensorsShard:
    """Minimal zero-copy raw-byte reader for a single .safetensors shard."""

    def __init__(self, path: Path):
        self.path = path
        self.fp = open(path, "rb")
        (hdr_len,) = struct.unpack("<Q", self.fp.read(8))
        self.header: dict[str, Any] = json.loads(self.fp.read(hdr_len).decode("utf-8"))
        self.data_start = 8 + hdr_len

    def read_bytes(self, tensor_name: str) -> bytes:
        entry = self.header[tensor_name]
        start, end = entry["data_offsets"]
        nbytes = end - start
        self.fp.seek(self.data_start + start)
        data = self.fp.read(nbytes)
        if len(data) != nbytes:
            raise EOFError(f"{self.path}:{tensor_name}: short read {len(data)} != {nbytes}")
        return data

    def close(self) -> None:
        self.fp.close()


class FitqReader:
    """Reads either a FITQ v1 (.fitq binary) or FITQ 2.0 (fitq_manifest.json + safetensors shards) checkpoint."""

    def __init__(self, path: Path, *, allow_partial: bool = False):
        self.path = path
        self.fp = None
        self._shards: dict[int, _SafetensorsShard] = {}

        manifest_path: Path | None = None
        if path.is_file() and path.name == "fitq_manifest.json":
            manifest_path = path
            self.root_dir = path.parent
        elif path.is_dir() and (path / "fitq_manifest.json").is_file():
            manifest_path = path / "fitq_manifest.json"
            self.root_dir = path
        else:
            self.root_dir = path if path.is_dir() else path.parent

        if manifest_path is not None:
            self._open_v2(manifest_path, allow_partial=allow_partial)
        else:
            self._open_v1(path)

    def _open_v1(self, path: Path) -> None:
        if path.is_dir():
            files = sorted(p for p in path.iterdir() if p.is_file() and p.suffix == ".fitq")
            if len(files) != 1:
                raise ValueError(f"Expected fitq_manifest.json (v2) or exactly 1 .fitq file (v1) in {path}, found {len(files)}")
            path = files[0]
        self.path = path
        self.version = 1
        self.srow_f32 = False
        self.input_major = False
        self.a8_block_size = 0
        self.fp = open(path, "rb")
        magic, version, hdr_len = struct.unpack("<4sIQ", self.fp.read(16))
        if magic != b"FITQ" or version != 1:
            raise ValueError(f"{path}: invalid FITQ header (magic={magic!r}, version={version})")
        hdr_bytes = self.fp.read(hdr_len)
        self.header = json.loads(hdr_bytes.decode("utf-8"))
        self.meta: dict[str, Any] = self.header["meta"]
        self.tensors: dict[str, dict[str, Any]] = self.header["tensors"]
        self.payload_start = 16 + hdr_len

    def _open_v2(self, manifest_path: Path, *, allow_partial: bool = False) -> None:
        raw_bytes = manifest_path.read_bytes()
        hdr = json.loads(raw_bytes.decode("utf-8"))
        if hdr.get("format") != "FITQ" or hdr.get("version") != 2:
            raise ValueError(f"{manifest_path}: unsupported FITQ manifest format={hdr.get('format')!r} version={hdr.get('version')!r}")
        if hdr.get("tile_order") != "input_major":
            raise ValueError(f"{manifest_path}: expected tile_order='input_major', got {hdr.get('tile_order')!r}")
        meta: dict[str, Any] = hdr["meta"]
        req_feats = meta.get("required_features") or []
        if req_feats:
            raise ValueError(f"{manifest_path}: unsupported required_features={req_feats!r}")
        if not allow_partial:
            if meta.get("partial") is not None:
                raise ValueError(f"{manifest_path}: refusing partial FITQ 2.0 checkpoint (meta.partial={meta['partial']!r})")
            if meta.get("trim") is not None:
                raise ValueError(f"{manifest_path}: refusing trimmed FITQ 2.0 checkpoint (meta.trim={meta['trim']!r})")
        names = meta.get("names")
        if not isinstance(names, dict) or set(names.keys()) != {"embedding", "experts", "head", "layers"}:
            raise ValueError(f"{manifest_path}: invalid meta.names={names!r}")
        sig = meta.get("signature")
        if isinstance(sig, str) and len(sig) == 64:
            needle = f'"signature":"{sig}"'.encode("ascii")
            repl = f'"signature":"{"0" * 64}"'.encode("ascii")
            if needle not in raw_bytes:
                raise ValueError(f"{manifest_path}: canonical meta.signature field not found")
            zeroed = raw_bytes.replace(needle, repl, 1)
            got_sig = hashlib.sha256(zeroed).hexdigest()
            if got_sig != sig:
                raise ValueError(f"{manifest_path}: meta.signature mismatch (got {got_sig}, expected {sig})")

        a8_bs = meta.get("a8_block_size", 128)
        if a8_bs is not None:
            if isinstance(a8_bs, bool) or not isinstance(a8_bs, int) or a8_bs < 16 or (a8_bs & (a8_bs - 1)) != 0:
                raise ValueError(f"{manifest_path}: invalid meta.a8_block_size={a8_bs!r}")

        tensors: dict[str, dict[str, Any]] = hdr["tensors"]
        for tname, rec in tensors.items():
            kind = rec.get("kind")
            if kind in ("packed", "packedrow"):
                code_name = rec.get("code")
                if code_name in FITQ_V1_CODES or code_name not in FITQ_V2_CODES:
                    raise ValueError(f"{manifest_path}: illegal code {code_name!r} for {tname} in FITQ v2")

        self.version = 2
        self.srow_f32 = True
        self.input_major = True
        self.a8_block_size = 0 if a8_bs is None else int(a8_bs)
        self.header = hdr
        self.meta = meta
        self.tensors = tensors
        self.shards_meta: list[dict[str, Any]] = meta["shards"]

    def _get_shard(self, shard_idx: int) -> _SafetensorsShard:
        if shard_idx not in self._shards:
            fname = self.shards_meta[shard_idx]["file"]
            self._shards[shard_idx] = _SafetensorsShard(self.root_dir / fname)
        return self._shards[shard_idx]

    def close(self) -> None:
        if self.fp is not None:
            self.fp.close()
            self.fp = None
        for sh in self._shards.values():
            sh.close()
        self._shards.clear()

    def read_part(self, rec: dict[str, Any], part_name: str) -> bytes:
        if self.version == 2:
            st_name = rec["parts"][part_name]
            return self._get_shard(int(rec["shard"])).read_bytes(st_name)
        off, nbytes = rec["parts"][part_name]
        self.fp.seek(self.payload_start + off)
        data = self.fp.read(nbytes)
        if len(data) != nbytes:
            raise EOFError(f"Short read for part {part_name}: got {len(data)}, expected {nbytes}")
        return data

    def read_exact_tensor(self, rec: dict[str, Any]) -> torch.Tensor:
        dtype_name = rec["dtype"]
        np_dt, torch_dt = SAFETENSORS_DTYPE[dtype_name]
        raw = self.read_part(rec, "data")
        arr = np.frombuffer(raw, dtype=np_dt).copy().reshape(rec["shape"])
        if dtype_name == "BF16":
            return torch.from_numpy(arr).view(torch.bfloat16)
        return torch.from_numpy(arr).to(torch_dt)


def pack_fitq_mat_header(
    code: int,
    rot_in: int,
    rot_out: int,
    rows: int,
    cols: int,
    sign_bytes: int,
    row_scale_bytes: int,
    out_sign_bytes: int,
    stream_bytes: int,
    slot_bytes: int,
    unit: float,
    centre: float,
    *,
    srow_f32: bool = False,
    a8_block_size: int = 0,
) -> bytes:
    rot_in_log2 = int(round(math.log2(rot_in)))
    rot_out_log2 = int(round(math.log2(rot_out)))
    assert (1 << rot_in_log2) == rot_in and (1 << rot_out_log2) == rot_out
    flags = (
        (FITQ_FLAG_ROT_IN if rot_in > 1 else 0)
        | (FITQ_FLAG_ROT_OUT if rot_out > 1 else 0)
        | (FITQ_FLAG_SROW_F32 if srow_f32 else 0)
        | (FITQ_FLAG_A8_BLK if a8_block_size > 0 else 0)
    )
    return struct.pack(
        "<IBBBBIIIIIIIff5I",
        FITQ_MAGIC,
        code,
        rot_in_log2,
        rot_out_log2,
        flags,
        rows,
        cols,
        sign_bytes,
        row_scale_bytes,
        out_sign_bytes,
        stream_bytes,
        slot_bytes,
        float(unit),
        float(centre),
        int(a8_block_size) if a8_block_size > 0 else 0,
        0, 0, 0, 0,
    )


def unpack_sign_bits(data: bytes, n: int) -> np.ndarray:
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")
    return bits[:n].copy()


def pack_sign_bits(bits: np.ndarray) -> bytes:
    n = bits.shape[0]
    n_bytes = ((n + 31) // 32) * 4
    padded = np.zeros(n_bytes * 8, dtype=np.uint8)
    padded[:n] = bits.astype(np.uint8)
    return np.packbits(padded, bitorder="little").tobytes()


def v_head_perm(num_k_heads: int, num_v_per_k: int) -> np.ndarray:
    return np.arange(num_k_heads * num_v_per_k, dtype=np.int64).reshape(num_k_heads, num_v_per_k).T.reshape(-1)


def reorder_v_rows_fitq(
    kind: str,
    code: int,
    N: int,
    K: int,
    row_offset: int,
    num_k_heads: int,
    num_v_per_k: int,
    head_v_dim: int,
    rot_out: int,
    streams: bytes,
    s_row: bytes,
    out_signs: bytes,
    *,
    srow_f32: bool = False,
    input_major: bool = False,
) -> tuple[bytes, bytes, bytes]:
    """Losslessly permute V-head blocks along output rows (requires rot_out <= head_v_dim)."""
    assert rot_out <= head_v_dim and (head_v_dim % rot_out) == 0
    assert (row_offset % 16) == 0 and (head_v_dim % 16) == 0
    perm = v_head_perm(num_k_heads, num_v_per_k)
    n_v = num_k_heads * num_v_per_k
    v_rows = n_v * head_v_dim
    assert row_offset + v_rows == N

    # Permute s_row
    sc_dt = np.uint32 if srow_f32 else np.uint16
    sc = np.frombuffer(s_row, dtype=sc_dt).copy()
    sc[row_offset:] = sc[row_offset:].reshape(n_v, head_v_dim)[perm].reshape(-1)
    s_row = sc.tobytes()

    # Permute out_signs if present
    if out_signs:
        bits = unpack_sign_bits(out_signs, N)
        bits[row_offset:] = bits[row_offset:].reshape(n_v, head_v_dim)[perm].reshape(-1)
        out_signs = pack_sign_bits(bits)

    # Permute streams (row-tile-major for v1, input_major [kt, nt, tb] for v2, or plain8 row-major)
    if kind == "plain8":
        arr = np.frombuffer(streams, dtype=np.uint8).copy().reshape(N, K)
        arr[row_offset:] = arr[row_offset:].reshape(n_v, head_v_dim, K)[perm].reshape(v_rows, K)
        streams = arr.tobytes()
    else:
        tb = FITQ_TILE_BYTES[code]
        nt, kt = N // 16, K // 16
        t0 = row_offset // 16
        ht = head_v_dim // 16
        if input_major:
            arr = np.frombuffer(streams, dtype=np.uint8).copy().reshape(kt, nt, tb)
            arr[:, t0:, :] = arr[:, t0:, :].reshape(kt, n_v, ht, tb)[:, perm, :, :].reshape(kt, n_v * ht, tb)
        else:
            arr = np.frombuffer(streams, dtype=np.uint8).copy().reshape(nt, kt, tb)
            arr[t0:] = arr[t0:].reshape(n_v, ht, kt, tb)[perm].reshape(n_v * ht, kt, tb)
        streams = arr.tobytes()

    return streams, s_row, out_signs


def reorder_v_cols_fitq(
    kind: str,
    code: int,
    N: int,
    K: int,
    num_k_heads: int,
    num_v_per_k: int,
    head_v_dim: int,
    rot_in: int,
    streams: bytes,
    in_signs: bytes,
    *,
    input_major: bool = False,
) -> tuple[bytes, bytes]:
    """Losslessly permute V-head blocks along input columns (requires rot_in <= head_v_dim)."""
    assert rot_in <= head_v_dim and (head_v_dim % rot_in) == 0
    assert (head_v_dim % 16) == 0
    perm = v_head_perm(num_k_heads, num_v_per_k)
    n_v = num_k_heads * num_v_per_k
    assert n_v * head_v_dim == K

    if in_signs:
        bits = unpack_sign_bits(in_signs, K)
        bits = bits.reshape(n_v, head_v_dim)[perm].reshape(-1)
        in_signs = pack_sign_bits(bits)

    if kind == "plain8":
        arr = np.frombuffer(streams, dtype=np.uint8).copy().reshape(N, K)
        arr = arr.reshape(N, n_v, head_v_dim)[:, perm, :].reshape(N, K)
        streams = arr.tobytes()
    else:
        tb = FITQ_TILE_BYTES[code]
        nt, kt = N // 16, K // 16
        ht = head_v_dim // 16
        if input_major:
            arr = np.frombuffer(streams, dtype=np.uint8).copy().reshape(kt, nt, tb)
            arr = arr.reshape(n_v, ht, nt, tb)[perm].reshape(kt, nt, tb)
        else:
            arr = np.frombuffer(streams, dtype=np.uint8).copy().reshape(nt, kt, tb)
            arr = arr.reshape(nt, n_v, ht, tb)[:, perm, :, :].reshape(nt, kt, tb)
        streams = arr.tobytes()

    return streams, in_signs


def transpose_packed_tiles_to_col_major(streams: bytes, N: int, K: int, code: int) -> bytes:
    """FITQ file [row_tile][col_tile][tb] -> libfitq/GGUF [col_tile][row_tile][tb]."""
    tb = FITQ_TILE_BYTES[code]
    nt, kt = N // 16, K // 16
    arr = np.frombuffer(streams, dtype=np.uint8).reshape(nt, kt, tb)
    return np.ascontiguousarray(arr.transpose(1, 0, 2)).tobytes()


def extract_bid(name: str) -> int | None:
    m = re.search(r"\.layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def is_expert_record(name: str) -> tuple[int, int, str] | None:
    # Matches e.g. model.language_model.layers.0.mlp.experts.5.gate_up (with optional .weight)
    m = re.search(r"\.layers\.(\d+)\.[^.]*\.experts\.(\d+)\.(gate_up|gate|up|down)(?:_proj)?(?:\.weight)?$", name)
    if m:
        return int(m.group(1)), int(m.group(2)), m.group(3)
    return None


def build_fitq_model_class(base_cls: type[ModelBase], reader: FitqReader, include_mtp: bool) -> type[ModelBase]:
    class FitqModel(base_cls):  # type: ignore[valid-type,misc]
        model_arch = base_cls.model_arch
        no_mtp = not include_mtp

        def index_tensors(self, remote_hf_model_id: str | None = None):
            # Populate index keys from FITQ header (no safetensors needed)
            res: dict[str, Any] = {}
            for name, rec in reader.tensors.items():
                if rec["kind"] == "signs":
                    continue
                if name.startswith("model.visual."):
                    continue
                if not include_mtp and name.startswith("mtp."):
                    continue
                res[name] = None
            return res

        def _fitq_norm_hf_name(self, name: str) -> str:
            # Map text-only language_model prefix when model_cls expects model.*
            if name.startswith("model.language_model."):
                # Check if direct mapping works; if not, strip language_model.
                try:
                    self.map_tensor_name(name, try_suffixes=(".weight", ".bias"))
                    return name
                except ValueError:
                    return "model." + name[len("model.language_model."):]
            return name

        def _add_exact_tensor(self, gguf_name: str, data_torch: torch.Tensor) -> None:
            data = data_torch.squeeze() if data_torch.ndim == 1 else data_torch
            n_dims = len(data.shape)
            # Match llama.cpp exact-tensor dtype conventions
            if n_dims <= 1 or gguf_name.endswith((".ssm_conv1d.weight", ".ssm_a", ".ssm_dt.bias", "_norm.weight", ".bias")):
                np_arr = data.to(torch.float32).numpy()
                raw_dtype = gguf.GGMLQuantizationType.F32
            elif self.ftype == gguf.LlamaFileType.MOSTLY_BF16:
                np_arr = data.to(torch.bfloat16).view(torch.uint16).numpy()
                raw_dtype = gguf.GGMLQuantizationType.BF16
            else:
                np_arr = data.to(torch.float16).numpy()
                raw_dtype = gguf.GGMLQuantizationType.F16
            self.gguf_writer.add_tensor(gguf_name, np_arr, raw_shape=data.shape, raw_dtype=raw_dtype)

        def _pack_dense_matrix(self, hf_name: str, rec: dict[str, Any]) -> None:
            kind = rec["kind"]
            N, K = int(rec["shape"][0]), int(rec["shape"][1])
            code = 7 if kind == "plain8" else FITQ_CODE_MAP[rec["code"]]
            rot_in = int(rec.get("rot_in", 1))
            rot_out = int(rec.get("rot_out", 1))
            unit = 1.0 if kind == "plain8" else float(rec["unit"])
            centre = 128.0 if kind == "plain8" else float(rec.get("centre", FITQ_CENTRE[code]))

            in_signs = b""
            if rot_in > 1:
                sign_rec = reader.tensors[rec["sign_in"]]
                in_signs = reader.read_part(sign_rec, "bits")
            s_row = reader.read_part(rec, "s_row")
            out_signs = reader.read_part(rec, "out_signs") if rot_out > 1 else b""
            streams = reader.read_part(rec, "u8" if kind == "plain8" else "streams")

            # Qwen3.5 / GDN V-head reordering (grouped -> tiled)
            num_k_heads = int(self.hparams.get("linear_num_key_heads", 0) or 0)
            num_v_heads = int(self.hparams.get("linear_num_value_heads", 0) or 0)
            if num_k_heads > 0 and num_v_heads > num_k_heads and ".linear_attn." in hf_name:
                head_k_dim = int(self.hparams["linear_key_head_dim"])
                head_v_dim = int(self.hparams["linear_value_head_dim"])
                num_v_per_k = num_v_heads // num_k_heads
                if ".in_proj_qkv." in hf_name:
                    qk_dim = 2 * num_k_heads * head_k_dim
                    streams, s_row, out_signs = reorder_v_rows_fitq(
                        kind, code, N, K, qk_dim, num_k_heads, num_v_per_k, head_v_dim, rot_out,
                        streams, s_row, out_signs, srow_f32=reader.srow_f32, input_major=reader.input_major,
                    )
                elif ".in_proj_z." in hf_name:
                    streams, s_row, out_signs = reorder_v_rows_fitq(
                        kind, code, N, K, 0, num_k_heads, num_v_per_k, head_v_dim, rot_out,
                        streams, s_row, out_signs, srow_f32=reader.srow_f32, input_major=reader.input_major,
                    )
                elif ".out_proj." in hf_name:
                    if rot_in <= head_v_dim and (head_v_dim % rot_in) == 0:
                        streams, in_signs = reorder_v_cols_fitq(
                            kind, code, N, K, num_k_heads, num_v_per_k, head_v_dim, rot_in,
                            streams, in_signs, input_major=reader.input_major,
                        )
                    else:
                        self._fitq_gdn_v_grouped = True

            if kind == "packed" and not reader.input_major:
                streams = transpose_packed_tiles_to_col_major(streams, N, K, code)

            hdr = pack_fitq_mat_header(
                code=code, rot_in=rot_in, rot_out=rot_out,
                rows=N, cols=K,
                sign_bytes=len(in_signs), row_scale_bytes=len(s_row), out_sign_bytes=len(out_signs),
                stream_bytes=len(streams), slot_bytes=0,
                unit=unit, centre=centre,
                srow_f32=reader.srow_f32,
                a8_block_size=reader.a8_block_size if (rot_in > 1 and reader.a8_block_size > 0) else 0,
            )
            meta_bytes = hdr + in_signs + s_row + out_signs

            mapped_hf = self._fitq_norm_hf_name(hf_name)
            gguf_name = self.map_tensor_name(mapped_hf)
            if not gguf_name.endswith(".weight"):
                raise ValueError(f"FITQ dense tensor {gguf_name} does not end with .weight")
            meta_name = gguf_name[:-7] + ".fitq_meta"

            w_arr = np.frombuffer(streams, dtype=np.uint8).reshape(N, len(streams) // N)
            m_arr = np.frombuffer(meta_bytes, dtype=np.int8)
            self.gguf_writer.add_tensor(gguf_name, w_arr, raw_dtype=FITQ_MAT_QTYPE[code])
            self.gguf_writer.add_tensor(meta_name, m_arr, raw_shape=(len(meta_bytes),), raw_dtype=gguf.GGMLQuantizationType.I8)

        def _pack_row_table(self, hf_name: str, rec: dict[str, Any]) -> None:
            kind = rec["kind"]
            R, d = int(rec["shape"][0]), int(rec["shape"][1])
            scale = reader.read_part(rec, "scale")
            if kind == "int8row":
                code = 7
                unit = 1.0
                centre = 128.0
                payload = reader.read_part(rec, "u8")
                raw_shape = (R, d)
                raw_dtype = gguf.GGMLQuantizationType.FTQ_INT8ROW
            else:
                code = FITQ_CODE_MAP[rec["code"]]
                unit = float(rec["unit"])
                centre = float(rec.get("centre", FITQ_CENTRE[code]))
                payload = reader.read_part(rec, "streams")
                row_stride = len(payload) // R
                raw_shape = (R, row_stride)
                raw_dtype = gguf.GGMLQuantizationType.FTQ_PACKEDROW

            hdr = pack_fitq_mat_header(
                code=code, rot_in=1, rot_out=1,
                rows=R, cols=d,
                sign_bytes=0, row_scale_bytes=len(scale), out_sign_bytes=0,
                stream_bytes=len(payload), slot_bytes=0,
                unit=unit, centre=centre,
            )
            meta_bytes = hdr + scale

            mapped_hf = self._fitq_norm_hf_name(hf_name)
            gguf_name = self.map_tensor_name(mapped_hf)
            if not gguf_name.endswith(".weight"):
                raise ValueError(f"FITQ row table {gguf_name} does not end with .weight")
            meta_name = gguf_name[:-7] + ".fitq_meta"

            self.gguf_writer.add_tensor(gguf_name, np.frombuffer(payload, dtype=np.uint8), raw_shape=raw_shape, raw_dtype=raw_dtype)
            self.gguf_writer.add_tensor(meta_name, np.frombuffer(meta_bytes, dtype=np.int8), raw_shape=(len(meta_bytes),), raw_dtype=gguf.GGMLQuantizationType.I8)

        def _pack_expert_bank(self, layer: int, proj: str, experts: dict[int, tuple[str, dict[str, Any]]]) -> None:
            n_experts = len(experts)
            parts_list = []
            max_slot = 0
            for e in range(n_experts):
                if e not in experts:
                    raise ValueError(f"Missing expert {e} in layer {layer} {proj}")
                _, rec = experts[e]
                kind = rec["kind"]
                N, K = int(rec["shape"][0]), int(rec["shape"][1])
                code = 7 if kind == "plain8" else FITQ_CODE_MAP[rec["code"]]
                rot_in = int(rec.get("rot_in", 1))
                rot_out = int(rec.get("rot_out", 1))
                unit = 1.0 if kind == "plain8" else float(rec["unit"])
                centre = 128.0 if kind == "plain8" else float(rec.get("centre", FITQ_CENTRE[code]))
                in_signs = reader.read_part(reader.tensors[rec["sign_in"]], "bits") if rot_in > 1 else b""
                s_row = reader.read_part(rec, "s_row")
                out_signs = reader.read_part(rec, "out_signs") if rot_out > 1 else b""
                streams = reader.read_part(rec, "u8" if kind == "plain8" else "streams")
                if kind == "packed" and not reader.input_major:
                    streams = transpose_packed_tiles_to_col_major(streams, N, K, code)
                meta_end = 64 + len(in_signs) + len(s_row) + len(out_signs)
                stream_off = (meta_end + 15) & ~15
                slot_need = (stream_off + len(streams) + 63) & ~63
                max_slot = max(max_slot, slot_need)
                parts_list.append((code, rot_in, rot_out, N, K, unit, centre, in_signs, s_row, out_signs, streams, stream_off))

            bank = bytearray(n_experts * max_slot)
            for e, (code, rot_in, rot_out, N, K, unit, centre, in_signs, s_row, out_signs, streams, stream_off) in enumerate(parts_list):
                hdr = pack_fitq_mat_header(
                    code=code, rot_in=rot_in, rot_out=rot_out,
                    rows=N, cols=K,
                    sign_bytes=len(in_signs), row_scale_bytes=len(s_row), out_sign_bytes=len(out_signs),
                    stream_bytes=len(streams), slot_bytes=max_slot,
                    unit=unit, centre=centre,
                    srow_f32=reader.srow_f32,
                    a8_block_size=reader.a8_block_size if (rot_in > 1 and reader.a8_block_size > 0) else 0,
                )
                base = e * max_slot
                meta_blob = hdr + in_signs + s_row + out_signs
                bank[base : base + len(meta_blob)] = meta_blob
                bank[base + stream_off : base + stream_off + len(streams)] = streams

            proj_map = {
                "gate_up": f"blk.{layer}.ffn_gate_up_exps.weight",
                "gate":    f"blk.{layer}.ffn_gate_exps.weight",
                "up":      f"blk.{layer}.ffn_up_exps.weight",
                "down":    f"blk.{layer}.ffn_down_exps.weight",
            }
            gguf_name = proj_map[proj]
            self.gguf_writer.add_tensor(
                gguf_name,
                np.frombuffer(bank, dtype=np.uint8),
                raw_shape=(n_experts, max_slot),
                raw_dtype=gguf.GGMLQuantizationType.FTQ_EXPS,
            )

        def prepare_tensors(self):
            self._fitq_gdn_v_grouped = False
            expert_groups: dict[tuple[int, str], dict[int, tuple[str, dict[str, Any]]]] = {}
            n_dense = 0
            n_exact = 0
            n_rows = 0

            for name, rec in reader.tensors.items():
                kind = rec["kind"]
                if kind == "signs":
                    continue
                if name.startswith("model.visual."):
                    continue
                if not include_mtp and name.startswith("mtp."):
                    continue

                exp_info = is_expert_record(name)
                if exp_info is not None:
                    layer, exp_id, proj = exp_info
                    expert_groups.setdefault((layer, proj), {})[exp_id] = (name, rec)
                    continue

                if kind == "exact":
                    t = reader.read_exact_tensor(rec)
                    mapped_hf = self._fitq_norm_hf_name(name)
                    bid = extract_bid(mapped_hf)
                    for out_name, out_tensor in self.modify_tensors(t, mapped_hf, bid):
                        self._add_exact_tensor(out_name, out_tensor)
                        n_exact += 1
                elif kind in ("packed", "plain8"):
                    self._pack_dense_matrix(name, rec)
                    n_dense += 1
                elif kind in ("int8row", "packedrow"):
                    self._pack_row_table(name, rec)
                    n_rows += 1
                else:
                    raise ValueError(f"Unsupported FITQ tensor kind {kind!r} for {name}")

            for (layer, proj), experts in sorted(expert_groups.items()):
                self._pack_expert_bank(layer, proj, experts)

            if self._fitq_gdn_v_grouped:
                self.gguf_writer.add_bool("fitq.gdn_v_grouped", True)

            logger.info(
                "FITQ repack complete: %d dense, %d expert banks, %d row tables, %d exact tensors%s",
                n_dense, len(expert_groups), n_rows, n_exact,
                " (fitq.gdn_v_grouped=true)" if self._fitq_gdn_v_grouped else "",
            )

    return FitqModel


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    ap = argparse.ArgumentParser(description="Convert a .fitq model to a FITQ GGUF for llama.cpp")
    ap.add_argument("fitq_path", type=Path, help="Path to a .fitq file or folder containing a .fitq file")
    ap.add_argument("--outfile", "-o", type=Path, required=True, help="Output .gguf file path")
    ap.add_argument("--hf-dir", type=Path, default=None, help="Directory with config.json and tokenizer files (default: fitq directory)")
    ap.add_argument("--include-mtp", action="store_true", help="Include MTP tensors if present")
    ap.add_argument("--outtype", choices=["bf16", "f16"], default="bf16", help="Dtype for 2D exact tensors (default: bf16)")
    args = ap.parse_args()

    fitq_path = args.fitq_path.resolve()
    config_dir = args.hf_dir.resolve() if args.hf_dir else (fitq_path if fitq_path.is_dir() else fitq_path.parent)
    if not (config_dir / "config.json").is_file():
        raise FileNotFoundError(f"config.json not found in {config_dir}; pass --hf-dir")

    reader = FitqReader(fitq_path)
    try:
        hparams = ModelBase.load_hparams(config_dir, False)
        arch = get_model_architecture(hparams, ModelType.TEXT)
        base_cls = get_model_class(arch)
        fitq_cls = build_fitq_model_class(base_cls, reader, include_mtp=args.include_mtp)
        ftype = gguf.LlamaFileType.MOSTLY_BF16 if args.outtype == "bf16" else gguf.LlamaFileType.MOSTLY_F16

        model = fitq_cls(
            dir_model=config_dir,
            ftype=ftype,
            fname_out=args.outfile.resolve(),
            is_big_endian=False,
            use_temp_file=False,
            eager=True,
            hparams=hparams,
        )
        model.write()
        logger.info("Wrote %s", args.outfile.resolve())
    finally:
        reader.close()


if __name__ == "__main__":
    main()
