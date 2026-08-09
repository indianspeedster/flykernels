"""v1 — the simplest thing that works: one element per thread, scalar copies.

Goal: get *anything* correct end to end. Do not vectorize, do not tune the block
size, do not worry about bandwidth. Later versions are where the performance
work goes.

--------------------------------------------------------------------------------
WHAT TO BUILD
--------------------------------------------------------------------------------
relu(x) = max(x, 0), elementwise.

ReLU has no cross-element structure, so you are free to treat the tensor as a
flat 1D buffer (``x.view(-1)``) or keep it 2D — your call, that choice is part
of the exercise.

Sketch of the naive shape:
  - one thread handles one element
  - tile   = BLOCK_THREADS elements per block
  - grid   = ceil(numel / tile)
  - thread i of block b handles element b * tile + i
  - the last block runs off the end -> those threads must not load or store

--------------------------------------------------------------------------------
API YOU WILL PROBABLY WANT
--------------------------------------------------------------------------------
  fx.block_idx.x, fx.thread_idx.x        launch coordinates
  X.shape.unpack()                       tensor extents (a bare scalar if rank 1)
  fx.make_layout(size, stride)           a layout
  fx.logical_divide(tensor, layout)      split a mode into (in-tile, which-tile)
  fx.slice(tensor, (None, i))            pick one tile / one thread's slot
  fx.make_copy_atom(ATOM[bits](), ty)    a copy atom (ATOM is in common.py)
  fx.make_rmem_tensor(n, ty)             a register fragment
  fx.copy_atom_call(atom, src, dst, pred=...)   move one atom, optionally masked
  fx.memref_load_vec / fx.memref_store_vec      register fragment <-> value
  value.maximumf(other)                  elementwise float max
  fx.full_like(value, 0.0)               a matching all-zeros value

Reference reading, in rough order of usefulness:
  FlyDSL/tests/kernels/test_vec_add.py       1D tiling with copy atoms
  FlyDSL/kernels/norm/softmax_kernel.py      the fast-path/generic-path split
  FlyDSL/docs/kernel_authoring_guide.md      @flyc.kernel / @flyc.jit, launch
  FlyDSL/docs/layout_system_guide.md         layout algebra
  FlyDSL/examples/01-vectorAdd.py            READ THE WARNING BELOW FIRST

--------------------------------------------------------------------------------
TRAPS (these cost real time; see docs/01-relu.md)
--------------------------------------------------------------------------------
1. The predication idiom in ``examples/01-vectorAdd.py`` is BROKEN in flydsl
   0.3.0. Coordinate tensors from ``make_identity_layout`` + ``flat_divide``
   advance by 1 per block index instead of by the tile extent, so
   ``elem_less(coord, shape)`` is true for every thread and the predicate masks
   nothing. That example writes 4024 elements past the end of its own output.
   Compute your predicate arithmetically from bid/tid instead.

2. A copy predicate is one bit PER ATOM, not per element. Matters from v2 on:
   a 128-bit atom that is half in bounds still moves all 4 (or 8) elements.

3. ``torch.equal(out, torch.relu(x))`` passing does NOT mean you are in bounds.
   Run ``pytest tests/test_relu.py -k out_of_bounds`` — those tests put a guard
   region behind the output and are the only ones that can catch an OOB write.

4. Use ``maximumf`` (propagates NaN, like torch.relu), not ``maxnumf``.

5. Writing a register fragment elementwise (``frag[i] = v``) and then copying it
   out can fail rmem SSA promotion. Use ``.fill()`` / ``.store()`` instead.
"""

from functools import lru_cache

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx  # noqa: F401
from flykernels.relu.common import ATOM, FX_DTYPE  # noqa: F401

NAME = "v2_vectorized"
SUMMARY = "128-bit copy atoms, vec elements per thread"

IMPLEMENTED = True

BLOCK_THREADS = 256
MAX_COPY_BITS = 128


def pick_vec_width(numel: int, elem_bits: int) -> int:
    """Widest per-thread vector that divides numel.

    The copy predicate is one bit per atom, so an atom must be entirely in
    bounds or entirely out. Requiring vec | numel guarantees that, and keeps
    every access naturally aligned.
    """
    vec = MAX_COPY_BITS // elem_bits
    while numel % vec:
        vec //= 2
    return vec


@lru_cache(maxsize=None)
def _build(torch_dtype, vec):
    """Trace the kernel once per dtype.

    Kept behind an lru_cache so repeated calls reuse one traced kernel — and so
    one stable JIT cache entry — instead of building a fresh closure each time.
    """
    elem_ty = FX_DTYPE[torch_dtype]  # noqa: F841
    #vec = 128 // elem_ty.width
    atom_bits = vec * elem_ty.width 


    @flyc.kernel
    def relu_kernel(X: fx.Tensor, Y: fx.Tensor):
        # TODO: bid / tid, tile the tensor, build the in-bounds predicate,
        # load -> max(x, 0) -> store.
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        numel = X.shape.unpack()

        base = bid* BLOCK_THREADS *vec + tid*vec
        in_bounds = fx.make_rmem_tensor(1, fx.Boolean)
        in_bounds[0] = base < numel
        tile = fx.make_layout(BLOCK_THREADS * vec, 1)
        one = fx.make_layout(vec, 1)

        eX = fx.logical_divide(fx.slice(fx.logical_divide(X, tile), (None, bid)), one)
        eY = fx.logical_divide(fx.slice(fx.logical_divide(Y, tile), (None, bid)), one)
        atom = fx.make_copy_atom(ATOM[atom_bits](), elem_ty)
        rX = fx.make_rmem_tensor(vec, elem_ty)
        rY = fx.make_rmem_tensor(vec, elem_ty)

        fx.copy_atom_call(atom, fx.slice(eX, (None, tid)), rX, pred=in_bounds)

        x = fx.memref_load_vec(rX)
        fx.memref_store_vec(x.maximumf(fx.full_like(x, 0.0)), rY)

        fx.copy_atom_call(atom, rY, fx.slice(eY, (None, tid)), pred=in_bounds)



    @flyc.jit
    def relu_launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        numel = X.shape.unpack()
        grid_x = (numel + BLOCK_THREADS*vec - 1) // (BLOCK_THREADS*vec)
        relu_kernel(X, Y).launch(grid=(grid_x, 1, 1), block=(BLOCK_THREADS, 1, 1), stream=stream)

    return relu_launch


def relu_into(x: torch.Tensor, out: torch.Tensor, stream) -> None:
    vec = pick_vec_width(x.numel(), FX_DTYPE[x.dtype].width)
    _build(x.dtype, vec)(x.view(-1), out.view(-1), stream=stream)



