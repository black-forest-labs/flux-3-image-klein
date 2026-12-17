"""Single-stream RoPE reuse in DiT.forward: no weights required, CPU-only.
Run: python -m unittest discover -s tests"""

import sys
import unittest
from pathlib import Path
from unittest import mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flux3 import dit  # noqa: E402
from flux3.dit import DiT, MODES, Packed, rope_embed  # noqa: E402


def grid_ids(n, h, w):
    """Image-style position ids (t, row*0.5, col*0.5, 0): autoencoder.latent_ids + pipeline.scaled_ids."""
    ids = torch.zeros(n, 4)
    ids[:, 1] = (torch.arange(n) // w) * 0.5
    ids[:, 2] = (torch.arange(n) % w) * 0.5
    return ids


def reference_ids(sizes):
    """Reference ids with the l axis separating references, as in pipeline.encode_references."""
    parts = []
    for i, n in enumerate(sizes):
        if n:
            part = grid_ids(n, 4, 4)
            part[:, 3] = -(1 + i)
            parts.append(part)
    return torch.cat(parts) if parts else torch.zeros(0, 4)


def build_pack(text_lengths, image_hw=(16, 16), ref_sizes=None):
    """A synthetic Packed with the real channel widths; token contents are irrelevant to RoPE.
    Mirrors pipeline.pack: one [text, image_cond, image] triple per sample. fp32 data: a fresh DiT()
    holds fp32 weights and CPU has no autocast to reconcile dtypes, as on CUDA."""
    ref_sizes = ref_sizes or [() for _ in text_lengths]
    n_img = image_hw[0] * image_hw[1]
    data, ids, timesteps, mode_indices = {}, {}, {}, {m: [] for m in MODES}
    counts = dict.fromkeys(MODES, 0)
    for s, text_len in enumerate(text_lengths):
        cond = reference_ids(ref_sizes[s])
        sample = {
            "image": (torch.zeros(n_img, 128), grid_ids(n_img, *image_hw)),
            "image_cond": (torch.zeros(cond.shape[0], 128), cond),
            "text": (torch.zeros(text_len, 20480),
                     torch.stack([torch.zeros(text_len)] * 3 + [torch.arange(text_len)], dim=-1)),
        }
        for m in MODES:
            tokens, pos = sample[m]
            start = counts[m]
            data[m] = tokens if m not in data else torch.cat([data[m], tokens])
            ids[m] = pos if m not in ids else torch.cat([ids[m], pos])
            counts[m] = start + tokens.shape[0]
            mode_indices[m].append((start, counts[m]))
    timesteps = {m: torch.zeros(data[m].shape[0]) for m in MODES}
    return Packed(data=data, ids=ids, timesteps=timesteps, mode_indices=mode_indices)


class SingleStreamRopeTest(unittest.TestCase):
    SCENARIOS = {
        "text_to_image": dict(text_lengths=[32]),
        "edit_one_reference": dict(text_lengths=[32], ref_sizes=[(4,)]),
        "edit_three_references": dict(text_lengths=[64], ref_sizes=[(4, 9, 2)]),
        "cfg_two_samples": dict(text_lengths=[32, 64], ref_sizes=[(4,), (4,)]),
        "ragged_references": dict(text_lengths=[32, 16], ref_sizes=[(), (4,)]),
    }

    def test_single_stream_is_bitwise_reuse_of_mode_tables(self):
        for name, kwargs in self.SCENARIOS.items():
            with self.subTest(name=name):
                packed = build_pack(**kwargs)
                freqs = {m: rope_embed(packed.ids[m][None]) for m in MODES if packed.ids[m].shape[0] > 0}
                gathered, ids_rows = [], []
                for s in range(packed.num_samples):
                    for m in MODES:
                        a, b = packed.mode_indices[m][s]
                        if b > a:
                            gathered.append(freqs[m][0, 0, a:b])
                            ids_rows.append(packed.ids[m][a:b])
                self.assertTrue(torch.equal(torch.cat(gathered)[None, None], rope_embed(torch.cat(ids_rows)[None])))

    def test_forward_runs_one_trig_pass_per_token(self):
        packed = build_pack([32, 64], ref_sizes=[(4,), (4,)])
        model = DiT()
        with mock.patch.object(dit, "rope_embed", wraps=dit.rope_embed) as spy:
            out = model(packed)
        total_rows = sum(call.args[0].shape[1] for call in spy.call_args_list)
        self.assertEqual(total_rows, sum(v.shape[0] for v in packed.ids.values()))
        self.assertEqual(out.shape, (2 * 16 * 16, 128))
        self.assertTrue(torch.isfinite(out.float()).all())


if __name__ == "__main__":
    unittest.main()
