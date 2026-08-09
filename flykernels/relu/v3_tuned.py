"""v3 — the same kernel as v2, with the launch geometry chosen by measurement.

This version exists to hold the tuning knobs and to record a negative result.

The plan was unrolling: give each thread ``UNROLL`` independent vectors and
issue *all* the loads before consuming any, so one thread keeps several requests
in flight instead of relying on occupancy alone to hide latency. That is the
standard move for a memory-bound kernel.

**It does not work here.** Sweeping threads-per-block x UNROLL on bf16 8192x8192
(``bench/sweep_relu.py``):

    threads         U=1         U=2         U=4         U=8
         64     7000 GB/s   6898 GB/s   6759 GB/s   6672 GB/s
        128     7023 GB/s   6906 GB/s   6681 GB/s   6543 GB/s
        256     7020 GB/s   6724 GB/s   6548 GB/s   6492 GB/s
        512     6974 GB/s   6723 GB/s   6504 GB/s   6709 GB/s
       1024     3212 GB/s   6560 GB/s   6639 GB/s   6764 GB/s

UNROLL hurts monotonically in every row. v2 was already bandwidth-saturated, so
extra in-flight loads per thread buy nothing, while the register pressure and
the 4x smaller grid cost real occupancy.

Nothing in the sweep is a win. The best cell is 128 threads at UNROLL=1, and it
beats 256 threads by 0.04% -- which is to say, by nothing; run-to-run spread at
this size is ~1.5%. (The 1024/U=1 cell at 3212 GB/s is unexplained; every
neighbour is ~7000. Left in rather than trimmed.)

So the shipped configuration is UNROLL=1, BLOCK_THREADS=128 -- the measured
optimum, not an improvement -- and the unroll machinery is kept only because the
sweep drives it.

Structurally the kernel still carries the extra layout level, which is worth
seeing even at UNROLL=1:

* The walk is block tile -> sub-tile ``u`` -> thread vector. Thread ``tid`` takes
  vector ``tid`` of *each* sub-tile, so within a sub-tile the whole block stays
  contiguous and coalesced. Handing each thread UNROLL *adjacent* vectors would
  scatter the block's accesses instead.
* The predicate stops being degenerate at UNROLL > 1: a thread issues UNROLL
  atoms at UNROLL different offsets, so each needs its own in-bounds bit.
"""

from functools import lru_cache

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

from flykernels.relu.common import ATOM, FX_DTYPE

NAME = "v3_tuned"
SUMMARY = "v2 with swept launch geometry (128 threads, no unroll)"
IMPLEMENTED = True

# Both chosen by bench/sweep_relu.py, not by reasoning.
BLOCK_THREADS = 128
UNROLL = 1

MAX_COPY_BITS = 128


def pick_vec_width(numel: int, elem_bits: int) -> int:
    """Widest per-thread vector that divides numel (see v2)."""
    vec = MAX_COPY_BITS // elem_bits
    while numel % vec:
        vec //= 2
    return vec


@lru_cache(maxsize=None)
def _build(torch_dtype, vec, unroll=UNROLL, block_threads=BLOCK_THREADS):
    elem_ty = FX_DTYPE[torch_dtype]
    atom_bits = vec * elem_ty.width
    sub_tile = block_threads * vec  # one sub-tile = one vector per thread
    tile_elems = sub_tile * unroll  # the whole block tile

    # known_block_size is required above 256 threads: the AMDGPU default
    # max_flat_workgroup_size is 256, and the launch is rejected without it.
    @flyc.kernel(known_block_size=[block_threads, 1, 1])
    def relu_kernel(X: fx.Tensor, Y: fx.Tensor):
        bid = fx.block_idx.x
        tid = fx.thread_idx.x
        numel = X.shape.unpack()

        block_tile = fx.make_layout(tile_elems, 1)
        sub = fx.make_layout(sub_tile, 1)
        one = fx.make_layout(vec, 1)

        # (numel,) -> this block's tile -> (sub_tile, UNROLL)
        sX = fx.logical_divide(fx.slice(fx.logical_divide(X, block_tile), (None, bid)), sub)
        sY = fx.logical_divide(fx.slice(fx.logical_divide(Y, block_tile), (None, bid)), sub)

        atom = fx.make_copy_atom(ATOM[atom_bits](), elem_ty)

        # Phase 1: issue every load. Nothing consumes a fragment yet, so all
        # UNROLL requests are outstanding together.
        loaded = []
        for u in fx.range_constexpr(unroll):
            base = bid * tile_elems + u * sub_tile + tid * vec
            pred = fx.make_rmem_tensor(1, fx.Boolean)
            pred[0] = base < numel

            eX = fx.logical_divide(fx.slice(sX, (None, u)), one)
            frag = fx.make_rmem_tensor(vec, elem_ty)
            fx.copy_atom_call(atom, fx.slice(eX, (None, tid)), frag, pred=pred)
            loaded.append((frag, pred))

        # Phase 2: consume and store.
        for u in fx.range_constexpr(unroll):
            frag, pred = loaded[u]
            x = fx.memref_load_vec(frag)
            out = fx.make_rmem_tensor(vec, elem_ty)
            fx.memref_store_vec(x.maximumf(fx.full_like(x, 0.0)), out)

            eY = fx.logical_divide(fx.slice(sY, (None, u)), one)
            fx.copy_atom_call(atom, out, fx.slice(eY, (None, tid)), pred=pred)

    @flyc.jit
    def relu_launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        numel = X.shape.unpack()
        grid_x = (numel + tile_elems - 1) // tile_elems
        relu_kernel(X, Y).launch(grid=(grid_x, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return relu_launch


def relu_into(x: torch.Tensor, out: torch.Tensor, stream) -> None:
    vec = pick_vec_width(x.numel(), FX_DTYPE[x.dtype].width)
    _build(x.dtype, vec)(x.view(-1), out.view(-1), stream=stream)
