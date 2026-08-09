#!/usr/bin/env python3
"""Sweep the v3 tuning knobs: threads per block x vectors per thread.

v3's kernel builder is parameterized on both, so this drives `_build` directly
rather than going through the version registry.

    python bench/sweep_relu.py
    python bench/sweep_relu.py --dtype fp32 --shape 8192 8192
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flykernels.bench import device_banner, time_us  # noqa: E402
from flykernels.relu.common import FX_DTYPE  # noqa: E402
from flykernels.relu.v3_unrolled import _build, pick_vec_width  # noqa: E402

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

BLOCKS = [64, 128, 256, 512, 1024]
UNROLLS = [1, 2, 4, 8]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    parser.add_argument("--shape", type=int, nargs=2, default=[8192, 8192])
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        sys.exit("no GPU visible")

    dtype = DTYPES[args.dtype]
    x = torch.randn(*args.shape, device="cuda", dtype=dtype)
    out = torch.empty_like(x)
    ref = torch.relu(x)
    xf, yf = x.view(-1), out.view(-1)

    vec = pick_vec_width(x.numel(), FX_DTYPE[dtype].width)
    moved = 2 * x.numel() * x.element_size()
    stream = torch.cuda.current_stream()

    print(f"\nReLU tuning sweep — {device_banner()}")
    print(f"{tuple(args.shape)} {args.dtype}, vec = {vec} elements ({vec * FX_DTYPE[dtype].width} bits)\n")

    header = f"{'threads':>8}" + "".join(f"{'U=' + str(u):>12}" for u in UNROLLS)
    print(header)
    print("-" * len(header))

    best = (0.0, None)
    for block in BLOCKS:
        line = f"{block:>8}"
        for unroll in UNROLLS:
            launch = _build(dtype, vec, unroll, block)
            launch(xf, yf, stream=stream)
            torch.cuda.synchronize()
            if not torch.equal(out, ref):
                line += f"{'WRONG':>12}"
                continue
            us = time_us(lambda: launch(xf, yf, stream=stream), args.iters, args.warmup)
            gbs = moved / (us / 1e6) / 1e9
            line += f"{gbs:>9.0f} GB/s"
            if gbs > best[0]:
                best = (gbs, (block, unroll))
        print(line)

    gbs, (block, unroll) = best
    print(f"\nbest: {gbs:.0f} GB/s at BLOCK_THREADS={block}, UNROLL={unroll}")

    ref_us = time_us(lambda: torch.clamp(x, min=0, out=out), args.iters, args.warmup)
    print(f"torch: {moved / (ref_us / 1e6) / 1e9:.0f} GB/s")


if __name__ == "__main__":
    main()
