"""Test NariQ native_trellis GGUF conversion with small synthetic checkpoints.

Run from the repository root:
    PYTHONPATH=gguf-py python3 -m unittest discover -s tests -p 'test_conversion_trellis.py' -v
"""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import unittest

import numpy as np
import torch
from safetensors.torch import save_file

import gguf

from conversion.trellis import (
    TrellisQwen35Model,
    VERSION,
    descriptor,
    exact_ints,
    parts_of,
    permutation,
    side,
)


def _coded_module(prefix: str, k: int, n: int, bits: int, seed: int,
                  perm_rows: np.ndarray | None = None,
                  perm_cols: np.ndarray | None = None) -> dict[str, torch.Tensor]:
    rng = np.random.default_rng(seed)
    kt, nt = k // 16, n // 16
    codes = rng.integers(-32768, 32768, size=(kt, nt, 16 * bits), dtype=np.int16)
    out: dict[str, torch.Tensor] = {
        f"{prefix}.trellis": torch.from_numpy(codes),
        f"{prefix}.block_scale": torch.from_numpy(rng.uniform(0.1, 2.0, size=(nt, kt)).astype(np.float16)),
        f"{prefix}.su": torch.from_numpy(rng.choice([-1.0, 1.0], size=(k,)).astype(np.float32)),
        f"{prefix}.sv": torch.from_numpy(rng.choice([-1.0, 1.0], size=(n,)).astype(np.float32)),
        f"{prefix}.row_scale": torch.from_numpy(rng.uniform(0.5, 1.5, size=(n,)).astype(np.float32)),
    }
    if perm_rows is not None:
        out[f"{prefix}.perm_rows"] = torch.from_numpy(perm_rows.astype(np.int64))
    if perm_cols is not None:
        out[f"{prefix}.perm_cols"] = torch.from_numpy(perm_cols.astype(np.int64))
    return out


class TestTrellisHelpers(unittest.TestCase):
    def test_side_and_descriptor(self):
        self.assertEqual(side("none", 32, None), (0, 0, 1))
        self.assertEqual(side("rht64", 64, None), (1, 64, 1))
        self.assertEqual(side("rhtp32", 64, None), (1, 32, 1))
        self.assertEqual(side("hadfull", 64, 16), (2, 0, 4))
        with self.assertRaises(ValueError):
            side("hadfull", 64, 12)
        with self.assertRaises(ValueError):
            side("unknown", 32, None)

        rec = {"rows": "rhtp16", "cols": "hadfull", "hadamard_cols": 16, "row_parts": [16, 16]}
        self.assertEqual(descriptor(rec, k=32, n=32), [1, 16, 1, 2, 0, 2, 2, 16, 16])
        with self.assertRaises(ValueError):
            descriptor({"rows": "none", "cols": "none", "row_parts": [16, 8]}, k=32, n=32)
        with self.assertRaises(ValueError):
            descriptor({"rows": "none", "cols": "none", "row_parts": [4] * 9}, k=32, n=36)

    def test_parts_of(self):
        base = ("trellis", "block_scale", "su", "sv", "row_scale")
        self.assertEqual(parts_of({"rows": "rht16", "cols": "none"}), base)
        self.assertEqual(parts_of({"rows": "rhtp16", "cols": "none"}), base + ("perm_rows",))
        self.assertEqual(parts_of({"rows": "none", "cols": "rhtp16"}), base + ("perm_cols",))
        self.assertEqual(parts_of({"rows": "rhtp16", "cols": "rhtp16"}), base + ("perm_rows", "perm_cols"))

    def test_exact_ints_and_permutation(self):
        arr = exact_ints(torch.tensor([1.0, -2.0, 3.0], dtype=torch.float32), np.int16, "x")
        np.testing.assert_array_equal(arr, np.array([1, -2, 3], dtype=np.int16))
        with self.assertRaises(ValueError):
            exact_ints(torch.tensor([1.5], dtype=torch.float32), np.int16, "frac")
        with self.assertRaises(ValueError):
            exact_ints(torch.tensor([40000.0], dtype=torch.float32), np.int16, "range")

        p = permutation(torch.tensor([2, 0, 1], dtype=torch.int64), 3, "p")
        np.testing.assert_array_equal(p, np.array([2, 0, 1], dtype=np.int64))
        with self.assertRaises(ValueError):
            permutation(torch.tensor([0, 0, 1], dtype=torch.int64), 3, "dup")


class TestTrellisConversion(unittest.TestCase):
    def _base_hparams(self, quant_config: dict) -> dict:
        return {
            "model_type": "qwen3_5_text",
            "architectures": ["Qwen3_5ForCausalLM"],
            "num_hidden_layers": 1,
            "hidden_size": 32,
            "intermediate_size": 32,
            "vocab_size": 32,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 16,
            "layer_types": ["linear_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 8,
            "linear_value_head_dim": 8,
            "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [1, 1, 0],
            },
            "quantization_config": quant_config,
        }

    def _run_model(self, tensors: dict[str, torch.Tensor], quant_config: dict,
                   hparams_override: dict | None = None, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            try:
                hparams = self._base_hparams(quant_config)
                if hparams_override:
                    hparams.update(hparams_override)
                (path / "config.json").write_text(json.dumps(hparams))
                save_file(tensors, str(path / "model.safetensors"))
                model = TrellisQwen35Model(
                    path, gguf.LlamaFileType.GUESSED, path / "out.gguf",
                    hparams=hparams, **kwargs,
                )
                model.set_gguf_parameters()
                model.prepare_tensors()
                out_tensors = {
                    name: (info.dtype, gguf.LazyNumpyTensor.to_eager(info.tensor).copy())
                    for name, info in model.gguf_writer.tensors[0].items()
                }
                kv = {k: v.value for k, v in model.gguf_writer.kv_data[0].items()}
                return out_tensors, kv
            except Exception as e:
                traceback.clear_frames(e.__traceback__)
                raise

    def test_coded_linear_vhead_and_permutations(self):
        # k=32, n=32 for out_proj (4 V-heads * head_dim 8 = 32); k=32, n=64 for in_proj_qkv (2*8*2 + 32 = 64)
        perm_cols = np.arange(31, -1, -1, dtype=np.int64)
        perm_rows = np.roll(np.arange(64, dtype=np.int64), 5)

        quant = {
            "quant_method": "native_trellis",
            "modules": {
                "layers.0.linear_attn.in_proj_qkv": {"bits": 3, "rows": "rhtp16", "cols": "rht16"},
                "layers.0.linear_attn.out_proj": {"bits": 2, "rows": "rht16", "cols": "rhtp16"},
                "layers.0.mlp.down_proj": {"bits": 4, "rows": "none", "cols": "hadfull", "hadamard_cols": 16},
            },
        }
        tensors: dict[str, torch.Tensor] = {}
        tensors.update(_coded_module("model.layers.0.linear_attn.in_proj_qkv", 32, 64, 3, seed=1, perm_rows=perm_rows))
        tensors.update(_coded_module("model.layers.0.linear_attn.out_proj", 32, 32, 2, seed=2, perm_cols=perm_cols))
        tensors.update(_coded_module("model.layers.0.mlp.down_proj", 32, 32, 4, seed=3))

        out, kv = self._run_model(tensors, quant)

        self.assertEqual(kv["trellis.version"], VERSION)
        self.assertEqual(kv["trellis.desc.blk.0.attn_qkv"], [1, 16, 1, 1, 16, 1, 1, 64])
        self.assertEqual(kv["trellis.desc.blk.0.ssm_out"], [1, 16, 1, 1, 16, 1, 1, 32])
        self.assertEqual(kv["trellis.desc.blk.0.ffn_down"], [0, 0, 1, 2, 0, 2, 1, 32])

        # Verify output-tile-major raw layout and side tensors
        dtype_down, raw_down = out["blk.0.ffn_down.weight"]
        self.assertEqual(dtype_down, gguf.GGMLQuantizationType.TRL4)
        expected_raw = np.ascontiguousarray(
            tensors["model.layers.0.mlp.down_proj.trellis"].numpy().transpose(1, 0, 2)
        ).view(np.uint8).reshape(32, 32 * 4 // 8)
        np.testing.assert_array_equal(raw_down, expected_raw)
        np.testing.assert_allclose(
            out["blk.0.ffn_down.trellis_post"][1],
            (tensors["model.layers.0.mlp.down_proj.sv"] * tensors["model.layers.0.mlp.down_proj.row_scale"]).numpy(),
        )

        # Verify V-head reordering composed with perm_rows (in_proj_qkv) and perm_cols (out_proj)
        # nk=2, nv=4 (2 per k), hv=8: grouped heads [k0v0, k0v1, k1v0, k1v1] -> tiled [k0v0, k1v0, k0v1, k1v1]
        v_perm = np.concatenate([np.arange(0, 8), np.arange(16, 24), np.arange(8, 16), np.arange(24, 32)])
        expected_qkv_pout = np.argsort(perm_rows)[np.concatenate([np.arange(32), 32 + v_perm])].astype(np.int32)
        np.testing.assert_array_equal(out["blk.0.attn_qkv.trellis_pout"][1], expected_qkv_pout)
        self.assertNotIn("blk.0.attn_qkv.trellis_pin", out)

        expected_out_pin = np.argsort(v_perm)[perm_cols].astype(np.int32)
        np.testing.assert_array_equal(out["blk.0.ssm_out.trellis_pin"][1], expected_out_pin)
        self.assertNotIn("blk.0.ssm_out.trellis_pout", out)

    def test_banded_lm_head_and_embed_tokens(self):
        vocab_order_lm = np.roll(np.arange(32, dtype=np.int64), 3)
        band0_perm = np.arange(15, -1, -1, dtype=np.int64)
        vocab_order_emb = np.roll(np.arange(32, dtype=np.int64), 7)

        quant = {
            "quant_method": "native_trellis",
            "modules": {},
            "lm_head": {
                "vocab": 32,
                "bands": [
                    {"key": "b0", "n": 16, "record": {"bits": 4, "rows": "rhtp16", "cols": "rht16"}},
                    {"key": "b1", "n": 16, "record": {"bits": 2, "rows": "none", "cols": "rht16"}},
                ],
            },
            "embed_bands": {
                "vocab": 32,
                "bands": [
                    {"key": "e0", "n": 16, "record": {"bits": 3, "rows": "none", "cols": "rht16"}},
                    {"key": "e1", "n": 16, "record": {"bits": 2, "rows": "none", "cols": "rht16"}},
                ],
            },
        }
        tensors: dict[str, torch.Tensor] = {
            "lm_head.weight": torch.zeros((32, 32), dtype=torch.float32),
            "lm_head.vocab_order": torch.from_numpy(vocab_order_lm),
            "model.embed_tokens.vocab_order": torch.from_numpy(vocab_order_emb),
        }
        for part, val in _coded_module("x", 32, 16, 4, seed=10, perm_rows=band0_perm).items():
            tensors[f"lm_head.band00_{part.split('.', 1)[1]}"] = val
        for part, val in _coded_module("x", 32, 16, 2, seed=11).items():
            tensors[f"lm_head.band01_{part.split('.', 1)[1]}"] = val
        for part, val in _coded_module("x", 32, 16, 3, seed=12).items():
            tensors[f"model.embed_tokens.band00_{part.split('.', 1)[1]}"] = val
        for part, val in _coded_module("x", 32, 16, 2, seed=13).items():
            tensors[f"model.embed_tokens.band01_{part.split('.', 1)[1]}"] = val

        out, kv = self._run_model(tensors, quant)

        self.assertEqual(kv["trellis.lm_head_bands"], 2)
        self.assertEqual(kv["trellis.embed_bands"], 2)
        self.assertNotIn("output.weight", out)
        self.assertEqual(out["output.band00.weight"][0], gguf.GGMLQuantizationType.TRL4)
        self.assertEqual(out["output.band01.weight"][0], gguf.GGMLQuantizationType.TRL2)
        self.assertEqual(out["token_embd.band00.weight"][0], gguf.GGMLQuantizationType.TRL3)
        self.assertEqual(out["token_embd.band01.weight"][0], gguf.GGMLQuantizationType.TRL2)

        # Band 0 row permutation must be folded into output.vocab_gather (no band00.trellis_pout)
        self.assertNotIn("output.band00.trellis_pout", out)
        expected_pos = np.concatenate([np.argsort(band0_perm), 16 + np.arange(16)])
        expected_gather = np.empty(32, dtype=np.int32)
        expected_gather[vocab_order_lm] = expected_pos
        np.testing.assert_array_equal(out["output.vocab_gather"][1], expected_gather)

        expected_emb_gather = np.empty(32, dtype=np.int32)
        expected_emb_gather[vocab_order_emb] = np.arange(32)
        np.testing.assert_array_equal(out["token_embd.vocab_gather"][1], expected_emb_gather)

    def test_error_conditions(self):
        # 1. Incomplete coded module
        quant = {
            "quant_method": "native_trellis",
            "modules": {"layers.0.mlp.down_proj": {"bits": 2, "rows": "none", "cols": "none"}},
        }
        incomplete = _coded_module("model.layers.0.mlp.down_proj", 32, 32, 2, seed=20)
        del incomplete["model.layers.0.mlp.down_proj.row_scale"]
        with self.assertRaisesRegex(ValueError, "incomplete coded modules"):
            self._run_model(incomplete, quant)

        # 2. Bit-width mismatch
        wrong_bits = _coded_module("model.layers.0.mlp.down_proj", 32, 32, 3, seed=21)
        with self.assertRaisesRegex(ValueError, "3-bit codes, record says 2"):
            self._run_model(wrong_bits, quant)

        # 3. Embedding band with rotated rows must fail
        bad_emb_quant = {
            "quant_method": "native_trellis",
            "modules": {},
            "embed_bands": {
                "vocab": 16,
                "bands": [{"key": "e0", "n": 16, "record": {"bits": 2, "rows": "rht16", "cols": "none"}}],
            },
        }
        bad_emb_tensors = {"model.embed_tokens.vocab_order": torch.arange(16, dtype=torch.int64)}
        for part, val in _coded_module("x", 32, 16, 2, seed=22).items():
            bad_emb_tensors[f"model.embed_tokens.band00_{part.split('.', 1)[1]}"] = val
        with self.assertRaisesRegex(ValueError, "a row lookup needs none"):
            self._run_model(bad_emb_tensors, bad_emb_quant)

        # 4. Non-native_trellis quant_method rejected
        with self.assertRaisesRegex(ValueError, "not a native trellis export"):
            self._run_model({}, {"quant_method": "other"})

    def test_cli_dispatch_rejects_unsupported_arch_and_mtp(self):
        repo_root = Path(__file__).resolve().parent.parent
        script = repo_root / "convert_hf_to_gguf.py"
        with tempfile.TemporaryDirectory() as directory:
            d = Path(directory)
            # Unsupported architecture with native_trellis must exit non-zero with clear error
            cfg = {
                "model_type": "llama",
                "architectures": ["LlamaForCausalLM"],
                "quantization_config": {"quant_method": "native_trellis", "modules": {}},
            }
            (d / "config.json").write_text(json.dumps(cfg))
            save_file({"model.embed_tokens.weight": torch.zeros((16, 16))}, str(d / "model.safetensors"))
            proc = subprocess.run(
                [sys.executable, str(script), str(d), "--outfile", str(d / "out.gguf"), "--dry-run"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("native_trellis exports are supported only for Qwen3.5 dense text models", proc.stderr + proc.stdout)

            # Qwen3.5 native_trellis with --mtp must exit non-zero
            cfg_q = self._base_hparams({"quant_method": "native_trellis", "modules": {}})
            (d / "config.json").write_text(json.dumps(cfg_q))
            proc_mtp = subprocess.run(
                [sys.executable, str(script), str(d), "--mtp", "--outfile", str(d / "out.gguf"), "--dry-run"],
                cwd=str(repo_root),
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(proc_mtp.returncode, 0)
            self.assertIn("--mtp is not supported for native_trellis exports", proc_mtp.stderr + proc_mtp.stdout)


if __name__ == "__main__":
    unittest.main()
