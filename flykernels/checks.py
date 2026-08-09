"""Correctness helpers, chiefly for catching out-of-bounds writes.

A kernel that scribbles past its output still passes ``torch.equal`` on that
output. The only way to see it is to own the memory immediately behind the
tensor and check it afterwards.
"""

import torch

SENTINEL = -7.0
GUARD_ELEMS = 8192


def guarded_output(numel: int, dtype: torch.dtype, guard: int = GUARD_ELEMS):
    """Return ``(out, buf)``: a length-``numel`` output backed by a larger buffer.

    ``buf[numel:]`` is filled with a sentinel. Run the kernel writing into
    ``out``, then call :func:`assert_guard_intact`.
    """
    buf = torch.full((numel + guard,), SENTINEL, device="cuda", dtype=dtype)
    return buf[:numel], buf


def assert_guard_intact(buf: torch.Tensor, numel: int) -> None:
    """Fail if anything wrote past element ``numel`` of ``buf``."""
    torch.cuda.synchronize()
    tail = buf[numel:]
    stomped = (tail != SENTINEL).nonzero().flatten()
    if stomped.numel():
        raise AssertionError(
            f"kernel wrote {stomped.numel()} element(s) past the end of a "
            f"{numel}-element output; first overrun at +{int(stomped[0])}, "
            f"last at +{int(stomped[-1])}"
        )
