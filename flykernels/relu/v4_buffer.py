"""v4 — CDNA buffer descriptors instead of a hand-written predicate.

``fx.rocdl.make_buffer_tensor`` wraps a tensor in an AMD *buffer resource*: a
descriptor carrying the base address and a record count. Accesses through it are
**range-checked in hardware** — an out-of-range load returns zero and an
out-of-range store is dropped, with no branch and no predicate register.

That deletes three things from v2/v3 at once:

* ``in_bounds`` and both ``pred=`` arguments
* the ``base = bid * tile + tid * vec`` index arithmetic that fed it — which is
  also what overflowed int32 and produced an illegal access at 2^31
What it does **not** delete is ``pick_vec_width``. Two things had to be measured
rather than assumed:

1. ``max_size=True`` is the default and sets the descriptor to ``0xFFFFFFFF`` --
   a range covering all of memory, checking nothing. With the default this
   kernel writes the whole padded grid, exactly like an unpredicated one.
   ``max_size=False`` is what actually turns bounds checking on.
2. Even with checking on, a 128-bit access that straddles the end of the buffer
   is *dropped*, not partially serviced. Memory stays intact -- the guard region
   is clean -- but the valid elements inside that access never get written, so
   the answer is wrong for any ``numel`` the vector width does not divide.

So hardware range checking buys memory safety, not correctness. The width rule
stays.

The cost is portability. ``fx.rocdl.*`` is CDNA-specific, so unlike v1-v3 this
will not compile for RDNA. That is the trade: hardware bounds checking for
target neutrality.
"""

from functools import lru_cache

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

from flykernels.relu.common import FX_DTYPE

NAME = "v4_buffer"
SUMMARY = "CDNA buffer descriptors, hardware range checking, no predicate"
IMPLEMENTED = True

BLOCK_THREADS = 128
MAX_COPY_BITS = 128


def pick_vec_width(numel: int, elem_bits: int) -> int:
    """Widest vector that divides numel — still needed, see the module docstring."""
    vec = MAX_COPY_BITS // elem_bits
    while numel % vec:
        vec //= 2
    return vec


@lru_cache(maxsize=None)
def _build(torch_dtype, vec, block_threads=BLOCK_THREADS):
    elem_ty = FX_DTYPE[torch_dtype]
    tile_elems = block_threads * vec

    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def relu_kernel(X: fx.Tensor, Y: fx.Tensor):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x

        # Wrap in buffer resources: every access below is range-checked.
        #
        # max_size=False is essential and is NOT the default. The default
        # (max_size=True) sets num_records to 0xFFFFFFFF, i.e. a descriptor that
        # covers all of memory and checks nothing -- despite the function's
        # docstring advertising "hardware OOB-checked loads / stores". With the
        # default this kernel writes every element of the padded grid.
        bX = fx.rocdl.make_buffer_tensor(X, max_size=False)
        bY = fx.rocdl.make_buffer_tensor(Y, max_size=False)

        tile = fx.make_layout(tile_elems, 1)
        one = fx.make_layout(vec, 1)

        eX = fx.logical_divide(fx.slice(fx.logical_divide(bX, tile), (None, bid)), one)
        eY = fx.logical_divide(fx.slice(fx.logical_divide(bY, tile), (None, bid)), one)

        atom = fx.make_copy_atom(fx.rocdl.BufferCopy(vec * elem_ty.width), elem_ty)
        rX = fx.make_rmem_tensor(vec, elem_ty)
        rY = fx.make_rmem_tensor(vec, elem_ty)

        fx.copy_atom_call(atom, fx.slice(eX, (None, tid)), rX)

        x = fx.memref_load_vec(rX)
        fx.memref_store_vec(x.maximumf(fx.full_like(x, 0.0)), rY)

        fx.copy_atom_call(atom, rY, fx.slice(eY, (None, tid)))

    @flyc.jit
    def relu_launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        numel = X.shape.unpack()
        grid_x = (numel + tile_elems - 1) // tile_elems
        relu_kernel(X, Y).launch(grid=(grid_x, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return relu_launch


def relu_into(x: torch.Tensor, out: torch.Tensor, stream) -> None:
    vec = pick_vec_width(x.numel(), FX_DTYPE[x.dtype].width)
    _build(x.dtype, vec)(x.view(-1), out.view(-1), stream=stream)
