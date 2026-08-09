"""Shared benchmarking / comparison helpers.

Every challenge gets the same treatment: run the FlyDSL kernel and the torch
operator over identical inputs, check they agree, then report latency and
achieved memory bandwidth side by side.
"""

import time
from dataclasses import dataclass

import torch

from flydsl.runtime.device import get_rocm_arch


@dataclass
class Result:
    name: str
    us: float
    gbytes_per_s: float

    @property
    def ms(self) -> float:
        return self.us / 1e3


def device_banner() -> str:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return f"{props.name} ({get_rocm_arch()}), torch {torch.__version__}"


def time_us(fn, iters: int = 100, warmup: int = 20) -> float:
    """Average wall time of ``fn`` in microseconds, measured with CUDA events.

    Warmup runs absorb JIT compilation and clock ramp; the timed region wraps
    the whole loop so per-launch event overhead is amortised.
    """
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    stop.record()
    torch.cuda.synchronize()

    return start.elapsed_time(stop) * 1e3 / iters


def host_dispatch_us(fn, iters: int = 200) -> float:
    """CPU time to submit one call, in microseconds — no device sync in the loop.

    A launch-bound kernel is one whose GPU time is below this number.
    """
    fn()
    torch.cuda.synchronize()

    start = time.perf_counter()
    for _ in range(iters):
        fn()
    elapsed = time.perf_counter() - start
    torch.cuda.synchronize()

    return elapsed / iters * 1e6


def measure(name: str, fn, moved_bytes: int, iters: int = 100, warmup: int = 20) -> Result:
    us = time_us(fn, iters=iters, warmup=warmup)
    return Result(name=name, us=us, gbytes_per_s=moved_bytes / (us / 1e6) / 1e9)


def print_table(rows: list[tuple[str, list[Result]]], baseline: str = "torch") -> None:
    """Print one row per case, one column group per implementation.

    ``rows`` is ``[(label, [Result, ...]), ...]``; every row must carry the same
    result names in the same order. The ``baseline`` column supplies the ratio.
    """
    if not rows:
        print("(nothing to report)")
        return

    names = [r.name for r in rows[0][1]]
    label_w = max(14, max(len(label) for label, _ in rows) + 2)

    header = f"{'case':<{label_w}}" + "".join(f"{n:>24}" for n in names)
    if baseline in names:
        header += f"{'vs ' + baseline:>12}"
    print(header)
    print("-" * len(header))

    for label, results in rows:
        line = f"{label:<{label_w}}"
        for r in results:
            line += f"{r.us:>10.1f} us {r.gbytes_per_s:>7.0f} GB/s"
        if baseline in names:
            ref = results[names.index(baseline)]
            best = min((r for r in results if r.name != baseline), key=lambda r: r.us, default=None)
            line += f"{ref.us / best.us:>11.2f}x" if best else " " * 12
        print(line)
