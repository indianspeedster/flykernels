"""Plumbing shared by every ReLU version. Not the exercise — the kernel is.

Anything here is deliberately boring: dtype mapping, argument validation, output
allocation. Keep kernel design decisions out of this file so each version stays
free to tile however it wants.
"""

import torch

import flydsl.expr as fx

# torch dtype -> FlyDSL element type
FX_DTYPE = {
    torch.float32: fx.Float32,
    torch.float16: fx.Float16,
    torch.bfloat16: fx.BFloat16,
}

# copy-atom bit width -> atom class. fx.make_copy_atom(ATOM[bits](), elem_ty)
ATOM = {
    8: fx.UniversalCopy8b,
    16: fx.UniversalCopy16b,
    32: fx.UniversalCopy32b,
    64: fx.UniversalCopy64b,
    128: fx.UniversalCopy128b,
}


def validate(x: torch.Tensor, out: torch.Tensor | None) -> torch.Tensor:
    """Check the inputs and return the output tensor, allocating if needed."""
    if not x.is_cuda:
        raise ValueError("expected a GPU tensor")
    if not x.is_contiguous():
        raise ValueError("expected a contiguous tensor")
    if x.dtype not in FX_DTYPE:
        raise ValueError(f"unsupported dtype {x.dtype}; expected one of {list(FX_DTYPE)}")

    if out is None:
        return torch.empty_like(x)
    if out.shape != x.shape or out.dtype != x.dtype or not out.is_contiguous():
        raise ValueError("`out` must be contiguous and match the input shape/dtype")
    if out.data_ptr() == x.data_ptr():
        raise ValueError("in-place is not supported; `out` must not alias `x`")
    return out


def resolve_stream(stream):
    return torch.cuda.current_stream() if stream is None else stream
