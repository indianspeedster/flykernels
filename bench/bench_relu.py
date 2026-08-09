#!/usr/bin/env python3
"""Benchmark every implemented ReLU version against ``torch.relu``.

ReLU is purely memory bound — read numel elements, write numel elements — so the
number that matters is achieved bandwidth against the HBM peak (~8 TB/s on
MI350X). Each implemented version gets a column, so the ladder is visible.

    python bench/bench_relu.py
    python bench/bench_relu.py --dtype bf16 --iters 200
    python bench/bench_relu.py --versions v1_naive,v2_vectorized
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flykernels.bench import device_banner, host_dispatch_us, measure, print_table  # noqa: E402
from flykernels.relu import VERSIONS, implemented, relu  # noqa: E402

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

SHAPES = [
    (4096, 4096),
    (8192, 8192),
    (16384, 8192),
    (32768, 8192),
    (4096, 14336),  # llama-ish MLP intermediate
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dtype", choices=[*DTYPES, "all"], default="all")
    parser.add_argument("--versions", help="comma-separated; default: every implemented one")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        sys.exit("no GPU visible")

    if args.versions:
        names = args.versions.split(",")
        unknown = [n for n in names if n not in VERSIONS]
        if unknown:
            sys.exit(f"unknown version(s) {unknown}; have {list(VERSIONS)}")
    else:
        names = list(implemented())

    if not names:
        sys.exit(
            "no ReLU version is implemented yet.\n"
            f"stubs waiting in flykernels/relu/: {list(VERSIONS)}\n"
            "implement one and set IMPLEMENTED = True."
        )

    dtypes = list(DTYPES.values()) if args.dtype == "all" else [DTYPES[args.dtype]]

    print(f"\nReLU (y = max(x, 0)) — {device_banner()}")
    print(f"versions: {', '.join(names)}   |   {args.iters} iters, {args.warmup} warmup\n")

    rows = []
    for dtype in dtypes:
        for shape in SHAPES:
            x = torch.randn(*shape, device="cuda", dtype=dtype)
            out = torch.empty_like(x)
            ref = torch.relu(x)
            moved = 2 * x.numel() * x.element_size()  # read x + write out

            results = []
            for name in names:
                relu(x, out=out, version=name)
                torch.cuda.synchronize()
                if not torch.equal(out, ref):
                    sys.exit(f"MISMATCH: {name} at {tuple(shape)} {dtype}")
                results.append(
                    measure(
                        name,
                        lambda n=name: relu(x, out=out, version=n),
                        moved,
                        args.iters,
                        args.warmup,
                    )
                )

            # torch.relu has no out= variant; clamp(min=0) is the same kernel.
            results.append(
                measure(
                    "torch",
                    lambda: torch.clamp(x, min=0, out=out),
                    moved,
                    args.iters,
                    args.warmup,
                )
            )

            label = f"{'x'.join(str(s) for s in shape)} {str(dtype).split('.')[-1]}"
            rows.append((label, results))

    print_table(rows)
    print("\nall shapes bit-exact vs torch.relu")

    # ReLU is trivially cheap on the GPU, so for small tensors the wall clock is
    # set by how fast the host can submit launches, not by the kernel.
    x = torch.randn(4096, 4096, device="cuda", dtype=torch.float16)
    y = torch.empty_like(x)
    fly_us = host_dispatch_us(lambda: relu(x, out=y, version=names[-1]))
    ref_us = host_dispatch_us(lambda: torch.clamp(x, min=0, out=y))
    print(f"\nhost dispatch per call: FlyDSL {fly_us:.1f} us, torch {ref_us:.1f} us")
    print("(anything with less GPU work than that is launch-bound, not bandwidth-bound)")


if __name__ == "__main__":
    main()
