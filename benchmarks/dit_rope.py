"""Measure per-forward RoPE table construction only, without weights.
Run: python -m benchmarks.dit_rope"""

import argparse
import json
import platform
import sys
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from flux3.dit import MODES, rope_embed  # noqa: E402


def grid(n, h, w):
    ids = torch.zeros(n, 4)
    ids[:, 1] = (torch.arange(n) // w) * 0.5
    ids[:, 2] = (torch.arange(n) % w) * 0.5
    return ids


def scenario(side, references, cfg):
    """ids per mode and the single-stream spans (m, a, b), as laid out by DiT.forward."""
    h = w = side // 16
    n_img = h * w
    text_lengths = [80, 320] if cfg else [320]
    n_samples = len(text_lengths)
    cond = []
    for i in range(references):
        part = grid(n_img, h, w)
        part[:, 3] = -(1 + i)
        cond.append(part)
    ids = {
        "image": torch.tile(grid(n_img, h, w), (n_samples, 1)),
        "image_cond": torch.cat(cond) if cond else torch.zeros(0, 4),
        "text": torch.cat([torch.stack([torch.zeros(t)] * 3 + [torch.arange(t)], dim=-1) for t in text_lengths]),
    }
    spans, offsets = [], dict.fromkeys(MODES, 0)
    for s in range(n_samples):
        for m in MODES:
            n = {"image": n_img, "image_cond": references * n_img, "text": text_lengths[s]}[m]
            if n:
                spans.append((m, offsets[m], offsets[m] + n))
            offsets[m] += n
    return ids, spans


def build_old(ids, spans):
    freqs = {m: rope_embed(ids[m][None]) for m in MODES if ids[m].shape[0] > 0}
    return freqs, rope_embed(torch.cat([ids[m][a:b] for m, a, b in spans])[None])


def build_new(ids, spans):
    freqs = {m: rope_embed(ids[m][None]) for m in MODES if ids[m].shape[0] > 0}
    return freqs, torch.cat([freqs[m][0, 0, a:b] for m, a, b in spans])[None, None]


def timed(build, args):
    start = perf_counter_ns()
    result = build(*args)
    return (perf_counter_ns() - start) / 1e6, result


def benchmark(args, warmup, repeats):
    _, old_single = build_old(*args)
    _, new_single = build_new(*args)
    assert torch.equal(old_single, new_single), "reuse must be bitwise identical to recomputation"
    del old_single, new_single
    samples = {build_old: [], build_new: []}
    for i in range(-warmup, repeats):
        for build in (build_old, build_new) if i % 2 else (build_new, build_old):
            elapsed, _ = timed(build, args)
            if i >= 0:
                samples[build].append(elapsed)
    old, new = samples[build_old], samples[build_new]
    return {
        "tokens": sum(v.shape[0] for v in args[0].values()),
        "before_ms": median(old),
        "after_ms": median(new),
        "speedup": median(old) / median(new),
        "median_saved_ms": median(a - b for a, b in zip(old, new)),
        "raw_before_ms": old,
        "raw_after_ms": new,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=30)
    options = parser.parse_args()
    if options.warmup < 0 or options.repeats < 1:
        parser.error("warmup must be nonnegative and repeats must be positive")
    cases = {
        "512": (512, 0, False),
        "1024": (1024, 0, False),
        "1024_edit": (1024, 1, False),
        "1024_cfg": (1024, 0, True),
    }
    results = {name: benchmark(scenario(*params), options.warmup, options.repeats) for name, params in cases.items()}
    print(
        json.dumps(
            {
                "scope": "per-forward RoPE table construction only",
                "system": platform.platform(),
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
                **vars(options),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
