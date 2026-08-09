#!/usr/bin/env python3
"""What the machine can actually do, so the ReLU ladder has an honest denominator.

The ladder reports "% of peak" against the 8000 GB/s HBM3E datasheet figure.
Nothing reaches a datasheet figure, so that percentage flatters low numbers and
understates high ones. This measures the real ceiling four ways:

  read-only    torch.sum       lower bound on pure-read bandwidth (a reduction,
                               so it carries a little arithmetic; read the
                               number as "at least this fast")
  write-only   torch.zero_     pure-write bandwidth, no read stream at all
  copy         flykernels.peak the exact ReLU access pattern minus the maximumf
  copy         torch.copy_     vendor reference for the same thing
  relu         v5 / torch      the ladder's best, for the comparison that matters

The line that matters is the last one printed: v5 as a fraction of the measured
copy peak rather than of the datasheet number.

Why copy and not read-only is the right ceiling: ReLU moves one byte in and one
byte out for every element, and a 1:1 mix is the worst case for DRAM bus
turnaround. A read-only kernel dodges that cost entirely, so it is an upper
bound the ladder can never approach. The copy kernel pays exactly the costs
ReLU pays.

    python bench/bench_copy.py
    python bench/bench_copy.py --dtype bf16 --shape 16384x8192
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flykernels.bench import device_banner, measure  # noqa: E402
from flykernels.peak import SPEC_PEAK_GBPS, copy_into  # noqa: E402
from flykernels.relu import relu  # noqa: E402

DTYPES = {"fp32": torch.float32, "fp16": torch.float16, "bf16": torch.bfloat16}

# Large enough to be bandwidth-bound rather than launch-bound (see the post's
# Part 4: anything under ~64 MB of traffic is measuring dispatch).
DEFAULT_SHAPE = (16384, 8192)


def parse_shape(text):
    try:
        return tuple(int(p) for p in text.lower().split("x"))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected e.g. 16384x8192, got {text!r}") from None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dtype", choices=list(DTYPES), default="bf16")
    parser.add_argument("--shape", type=parse_shape, default=DEFAULT_SHAPE)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--relu-version", default="v5_nontemporal")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        sys.exit("no GPU visible")

    dtype = DTYPES[args.dtype]
    x = torch.randn(*args.shape, device="cuda", dtype=dtype)
    out = torch.empty_like(x)

    n_bytes = x.numel() * x.element_size()  # one stream
    both = 2 * n_bytes  # read + write

    print(f"\npeak bandwidth reference — {device_banner()}")
    print(
        f"{'x'.join(str(s) for s in args.shape)} {args.dtype}"
        f"   |   {n_bytes / 1e6:.0f} MB per stream"
        f"   |   {args.iters} iters, {args.warmup} warmup\n"
    )

    def run(label, fn, moved):
        r = measure(label, fn, moved, args.iters, args.warmup)
        pct = r.gbytes_per_s / SPEC_PEAK_GBPS * 100
        print(f"  {label:<28}{moved / 1e6:>8.0f} MB{r.us:>10.1f} us{r.gbytes_per_s:>10.0f} GB/s{pct:>9.0f}%")
        return r

    print(f"  {'measurement':<28}{'traffic':>11}{'time':>13}{'bandwidth':>15}{'% spec':>9}")
    print("  " + "-" * 74)

    # Read-only and write-only bracket the copy from both sides.
    read_only = run("read-only   torch.sum", lambda: torch.sum(x), n_bytes)
    write_only = run("write-only  torch.zero_", lambda: out.zero_(), n_bytes)

    copy_fly = run("copy        flydsl", lambda: copy_into(x, out), both)
    copy_torch = run("copy        torch.copy_", lambda: out.copy_(x), both)

    relu_fly = run(f"relu        {args.relu_version}", lambda: relu(x, out=out, version=args.relu_version), both)
    run("relu        torch", lambda: torch.clamp(x, min=0, out=out), both)

    peak = max(copy_fly.gbytes_per_s, copy_torch.gbytes_per_s)
    winner = "flydsl" if copy_fly.gbytes_per_s >= copy_torch.gbytes_per_s else "torch"

    print(f"\n  achievable copy peak: {peak:.0f} GB/s ({winner}) — "
          f"{peak / SPEC_PEAK_GBPS * 100:.0f}% of the {SPEC_PEAK_GBPS:.0f} GB/s datasheet figure")
    print(f"  read-only reaches {read_only.gbytes_per_s:.0f} GB/s and write-only "
          f"{write_only.gbytes_per_s:.0f} GB/s; neither pays for bus turnaround, so")
    print("  neither is a ceiling the ladder can be measured against.")
    print(f"\n  >>> {args.relu_version} is at {relu_fly.gbytes_per_s / peak * 100:.1f}% of the achievable copy peak")
    print(f"      (it reports {relu_fly.gbytes_per_s / SPEC_PEAK_GBPS * 100:.0f}% against the datasheet number)")

    gap = copy_fly.gbytes_per_s - relu_fly.gbytes_per_s
    print(f"\n  cost of the maximumf: {gap:.0f} GB/s ({gap / copy_fly.gbytes_per_s * 100:+.1f}%) — "
          "same kernel, arithmetic deleted.")
    print("  Anything inside ~1.5% is run-to-run noise at this size.\n")


if __name__ == "__main__":
    main()
