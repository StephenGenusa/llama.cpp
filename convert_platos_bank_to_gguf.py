#!/usr/bin/env python3
"""Convert a platos-key SubjectDeltaBank (.npz) + optional InHookUncertaintyGate (.npz) to .platos.gguf."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Prefer in-tree gguf-py
_GGUF_PY = Path(__file__).resolve().parent / "gguf-py"
if _GGUF_PY.is_dir():
    sys.path.insert(0, str(_GGUF_PY))

import gguf

INT4_GROUP_SIZE = 64


def _load_gate(path: Path, expected_d: int, expected_layer: int) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as g:
        w_last = np.ascontiguousarray(g["w_last"], dtype=np.float32).reshape(-1)
        w_subj = np.ascontiguousarray(g["w_subj"], dtype=np.float32).reshape(-1)
        bias = float(g["bias"])
        layer = int(g["layer"])
        if w_last.shape != (expected_d,) or w_subj.shape != (expected_d,):
            raise ValueError(
                f"Gate shape mismatch: w_last={w_last.shape}, w_subj={w_subj.shape}, expected ({expected_d},)"
            )
        if not math.isfinite(bias) or not np.all(np.isfinite(w_last)) or not np.all(np.isfinite(w_subj)):
            raise ValueError("Gate weights and bias must be finite")
        if layer != expected_layer:
            raise ValueError(f"Gate layer ({layer}) != bank recipient_layer ({expected_layer})")
    return {"w_last": w_last, "w_subj": w_subj, "bias": bias}


def convert_bank(
    bank_npz: Path,
    out_gguf: Path,
    *,
    gate_npz: Path | None = None,
    write_locus: str | None = None,
    patch_span: str | None = None,
    alpha_override: float | None = None,
    threshold_override: float | None = None,
) -> Path:
    with np.load(bank_npz, allow_pickle=False) as d:
        kind = str(d["subject_bank_kind"]) if "subject_bank_kind" in d.files else "subject_delta_bank"
        if kind != "subject_delta_bank":
            raise ValueError(f"Unsupported archive kind: {kind!r}")

        storage = str(d["storage"])
        subjects: list[str] = [str(s) for s in json.loads(str(d["subjects"]))]
        recipient_layer = int(d["recipient_layer"])
        hidden_size = int(d["hidden_size"])
        alpha = float(alpha_override) if alpha_override is not None else float(d["alpha"])
        tau_raw = float(d["confidence_threshold"])
        threshold = float(threshold_override) if threshold_override is not None else tau_raw
        donor_model = str(d["donor_model"]) if "donor_model" in d.files else ""
        recipient_model = str(d["recipient_model"]) if "recipient_model" in d.files else ""
        donor_layer = int(d["donor_layer"]) if "donor_layer" in d.files else -1
        metadata: dict[str, Any] = json.loads(str(d["metadata"])) if "metadata" in d.files else {}

        vectors = np.array(d["vectors"], copy=True)
        scales = np.array(d["scales"], copy=True) if "scales" in d.files else None
        pca_mean = np.array(d["pca_mean"], copy=True) if "pca_mean" in d.files else None
        pca_comp = np.array(d["pca_components"], copy=True) if "pca_components" in d.files else None

    if len(subjects) == 0:
        raise ValueError("SubjectDeltaBank has 0 subjects")
    if recipient_layer < 1 or hidden_size < 1:
        raise ValueError(f"Invalid geometry: recipient_layer={recipient_layer}, hidden_size={hidden_size}")
    if not math.isfinite(alpha):
        raise ValueError(f"Non-finite alpha: {alpha}")
    if not math.isnan(threshold) and not math.isfinite(threshold):
        raise ValueError(f"Non-finite confidence_threshold: {threshold}")
    if not math.isnan(threshold) and threshold < 0.0:
        threshold = float("nan")

    # Reconstruct pca_fp16 to fp16 so C++ only decodes direct row formats
    if storage == "pca_fp16":
        if pca_mean is None or pca_comp is None:
            raise ValueError("pca_fp16 bank missing pca_mean or pca_components")
        recon = (vectors.astype(np.float32) @ pca_comp.astype(np.float32)) + pca_mean.astype(np.float32)[None, :]
        vectors = np.ascontiguousarray(recon, dtype=np.float16)
        scales = None
        storage = "fp16"

    n_subj = len(subjects)
    if vectors.ndim != 2 or vectors.shape[0] != n_subj:
        raise ValueError(f"Expected vectors shape ({n_subj}, cols), got {vectors.shape}")

    if storage == "int8":
        if vectors.shape != (n_subj, hidden_size):
            raise ValueError(f"int8 vectors shape {vectors.shape} != ({n_subj}, {hidden_size})")
        if scales is None or scales.shape != (n_subj,):
            raise ValueError(f"int8 scales shape mismatch: expected ({n_subj},)")
        vectors = np.ascontiguousarray(vectors, dtype=np.int8)
        scales = np.ascontiguousarray(scales, dtype=np.float32)
    elif storage == "int4":
        n_groups = (hidden_size + INT4_GROUP_SIZE - 1) // INT4_GROUP_SIZE
        packed_cols = (n_groups * INT4_GROUP_SIZE) // 2
        if vectors.shape != (n_subj, packed_cols):
            raise ValueError(f"int4 vectors shape {vectors.shape} != ({n_subj}, {packed_cols})")
        if scales is None or scales.shape != (n_subj, n_groups):
            raise ValueError(f"int4 scales shape {None if scales is None else scales.shape} != ({n_subj}, {n_groups})")
        # Store packed nibbles as raw I8 bytes (ggml has GGML_TYPE_I8, not U8) and decode via (uint8_t)
        vectors = np.ascontiguousarray(vectors, dtype=np.uint8).view(np.int8)
        scales = np.ascontiguousarray(scales, dtype=np.float16)
    elif storage == "fp16":
        if vectors.shape != (n_subj, hidden_size):
            raise ValueError(f"fp16 vectors shape {vectors.shape} != ({n_subj}, {hidden_size})")
        vectors = np.ascontiguousarray(vectors, dtype=np.float16)
        scales = None
    elif storage == "fp32":
        if vectors.shape != (n_subj, hidden_size):
            raise ValueError(f"fp32 vectors shape {vectors.shape} != ({n_subj}, {hidden_size})")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        scales = None
    else:
        raise ValueError(f"Unsupported storage format: {storage!r}")

    locus = write_locus or str(metadata.get("write_locus") or "bundle")
    if locus not in ("bundle", "ffn_out"):
        raise ValueError(f"Unsupported write_locus: {locus!r}; expected 'bundle' or 'ffn_out'")
    span = patch_span or str(metadata.get("patch_span") or "last")
    if span not in ("last", "all"):
        raise ValueError(f"Unsupported patch_span: {span!r}; expected 'last' or 'all'")

    gate_data = _load_gate(gate_npz, hidden_size, recipient_layer) if gate_npz is not None else None

    # Extract optional aliases mapping from metadata (matching normalize_subject whitespace folding)
    subj_to_idx = {" ".join(s.split()).lower(): i for i, s in enumerate(subjects)}
    alias_keys: list[str] = []
    alias_targets: list[int] = []
    raw_aliases = metadata.get("aliases")
    if isinstance(raw_aliases, dict):
        for al, canon in raw_aliases.items():
            idx = subj_to_idx.get(" ".join(str(canon).split()).lower())
            if idx is not None and str(al).strip():
                alias_keys.append(" ".join(str(al).split()))
                alias_targets.append(idx)

    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_gguf), arch="platos_bank")
    writer.add_string("general.type", "platos_bank")
    writer.add_uint32("platos.version", 1)
    writer.add_uint32("platos.recipient_layer", recipient_layer)
    writer.add_uint32("platos.hidden_size", hidden_size)
    writer.add_uint32("platos.int4_group_size", INT4_GROUP_SIZE)
    writer.add_string("platos.write_locus", locus)
    writer.add_string("platos.patch_span", span)
    writer.add_string("platos.storage", storage)
    writer.add_float32("platos.alpha", float(alpha))
    writer.add_float32("platos.confidence_threshold", float(threshold))
    writer.add_string("platos.donor_model", donor_model)
    writer.add_string("platos.recipient_model", recipient_model)
    writer.add_int32("platos.donor_layer", donor_layer)
    writer.add_array("platos.subjects", subjects)
    if alias_keys:
        writer.add_array("platos.alias_keys", alias_keys)
        writer.add_key_value("platos.alias_targets", alias_targets, gguf.GGUFValueType.ARRAY, gguf.GGUFValueType.UINT32)

    # NumPy (N, cols) -> GGUF ne = [cols, N]
    writer.add_tensor("platos.vectors", vectors)
    if scales is not None:
        writer.add_tensor("platos.scales", scales)

    if gate_data is not None:
        writer.add_bool("platos.has_gate", True)
        writer.add_float32("platos.gate.bias", float(gate_data["bias"]))
        writer.add_tensor("platos.gate.w_last", gate_data["w_last"])
        writer.add_tensor("platos.gate.w_subj", gate_data["w_subj"])
    else:
        writer.add_bool("platos.has_gate", False)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    print(
        f"Converted {bank_npz.name} -> {out_gguf} ({out_gguf.stat().st_size / 1e6:.2f} MB) | "
        f"subjects={n_subj} aliases={len(alias_keys)} layer=L{recipient_layer} d={hidden_size} "
        f"storage={storage} locus={locus} span={span} alpha={alpha} gate={gate_data is not None}"
    )
    return out_gguf


def main() -> None:
    p = argparse.ArgumentParser(description="Convert platos-key SubjectDeltaBank (.npz) to .platos.gguf")
    p.add_argument("bank_npz", type=Path, help="Input SubjectDeltaBank .npz file")
    p.add_argument("-o", "--outfile", type=Path, required=True, help="Output .platos.gguf path")
    p.add_argument("--gate", type=Path, default=None, help="Optional InHookUncertaintyGate .npz file")
    p.add_argument("--write-locus", choices=("bundle", "ffn_out"), default=None)
    p.add_argument("--patch-span", choices=("last", "all"), default=None)
    p.add_argument("--alpha", type=float, default=None, help="Override default bank alpha")
    p.add_argument("--threshold", type=float, default=None, help="Override confidence threshold (NaN = ungated)")
    args = p.parse_args()

    convert_bank(
        args.bank_npz,
        args.outfile,
        gate_npz=args.gate,
        write_locus=args.write_locus,
        patch_span=args.patch_span,
        alpha_override=args.alpha,
        threshold_override=args.threshold,
    )


if __name__ == "__main__":
    main()
