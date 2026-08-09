"""Measuring the machine, so the kernels have something honest to be a % of.

Every "% of peak" figure in the ReLU ladder divides by 8000 GB/s -- the HBM3E
datasheet number for MI350X. No kernel reaches a datasheet number. Refresh,
bank conflicts and read/write bus turnaround are all paid out of it, and ReLU's
1:1 read:write ratio is the worst case for turnaround specifically: the memory
bus has to reverse direction constantly, and every reversal costs idle cycles.

So the real ceiling for the ReLU ladder is not 8000 GB/s. It is whatever a
kernel that does *nothing but the same data movement* achieves -- a straight
copy, same access pattern, same atom width, same cache modifiers, with the
``maximumf`` deleted. That is what this module builds.

The copy kernel here is v5_nontemporal with the arithmetic removed and nothing
else changed, which makes the comparison exact: any gap between it and v5 is
the cost of the ``max``, and any gap between it and 8000 GB/s is the machine.

    python bench/bench_copy.py
"""

from functools import lru_cache

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flykernels.relu.common import FX_DTYPE, resolve_stream, validate

# The datasheet figure. Present so it can be cited and then argued with.
SPEC_PEAK_GBPS = 8000.0

BLOCK_THREADS = 128
MAX_COPY_BITS = 128

CACHED = 0
NONTEMPORAL = 2

# Same choice v5 shipped: cached loads, non-temporal stores.
NT_LOAD = CACHED
NT_STORE = NONTEMPORAL


def pick_vec_width(numel: int, elem_bits: int) -> int:
    """Widest per-thread vector that divides numel (see relu/v2_vectorized)."""
    vec = MAX_COPY_BITS // elem_bits
    while numel % vec:
        vec //= 2
    return vec


@lru_cache(maxsize=None)
def _build(torch_dtype, vec, nt_load=NT_LOAD, nt_store=NT_STORE, block_threads=BLOCK_THREADS):
    elem_ty = FX_DTYPE[torch_dtype]
    atom_bits = vec * elem_ty.width
    tile_elems = block_threads * vec

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def copy_kernel(X: fx.Tensor, Y: fx.Tensor):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        bX = fx.rocdl.make_buffer_tensor(X, max_size=False)
        bY = fx.rocdl.make_buffer_tensor(Y, max_size=False)

        tile = fx.make_layout(tile_elems, 1)
        one = fx.make_layout(vec, 1)

        eX = fx.logical_divide(fx.slice(fx.logical_divide(bX, tile), (None, bid)), one)
        eY = fx.logical_divide(fx.slice(fx.logical_divide(bY, tile), (None, bid)), one)

        load_atom = fx.make_copy_atom(fx.rocdl.BufferCopy(atom_bits, nt_load), elem_ty)
        store_atom = fx.make_copy_atom(fx.rocdl.BufferCopy(atom_bits, nt_store), elem_ty)

        # The only difference from v5: the fragment goes straight back out
        # instead of through maximumf.
        r = fx.make_rmem_tensor(vec, elem_ty)
        fx.copy_atom_call(load_atom, fx.slice(eX, (None, tid)), r)
        fx.copy_atom_call(store_atom, r, fx.slice(eY, (None, tid)))

    @flyc.jit
    def copy_launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        numel = X.shape.unpack()
        grid_x = (numel + tile_elems - 1) // tile_elems
        copy_kernel(X, Y).launch(grid=(grid_x, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return copy_launch


def copy_into(x: torch.Tensor, out: torch.Tensor, stream=None) -> None:
    """Pure device-to-device copy through the v5 code path."""
    vec = pick_vec_width(x.numel(), FX_DTYPE[x.dtype].width)
    _build(x.dtype, vec)(x.view(-1), out.view(-1), stream=resolve_stream(stream))


def copy(x: torch.Tensor, out: torch.Tensor | None = None, stream=None) -> torch.Tensor:
    out = validate(x, out)
    copy_into(x, out, stream)
    return out
