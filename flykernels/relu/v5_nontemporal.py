"""v5 — v4 plus non-temporal cache hints.

ReLU streams: every element is read once and written once, and nothing is ever
revisited. Caching either stream is pure pollution — the lines are evicted long
before anyone could reuse them, and they displace whatever else the L2 was
holding.

CDNA buffer atoms take a cache modifier for exactly this: ``BufferCopy(bits,
cache_modifier)`` where ``0`` is normal and ``2`` is non-temporal. The load and
the store are given separate atoms here so the two can be set independently --
the asymmetry matters, since the store stream is the one with no conceivable
reuse, while the load stream at least passes through L2 once.

Measured, bf16 8192x8192:

    load=cached  store=cached    7077 GB/s
    load=cached  store=nt        7092 GB/s   <- shipped
    load=nt      store=cached    6231 GB/s
    load=nt      store=nt        6244 GB/s

The theory half worked. A non-temporal *store* is free-to-marginal (+0.2%, inside
the noise), which is what "this data is never read again" should look like. A
non-temporal *load* costs 12%: the input stream evidently does benefit from
passing through cache, presumably because hardware prefetch and coalescing work
on cached lines and lose their footing without them.

At this shape it reads as another negative result. It is not -- sweeping the
working set (``bench/sweep_relu.py``) finds a band where it is worth 22%:

    total traffic    v4 cached    v5 nt-store    gain
          134 MB      5805 GB/s     5803 GB/s    1.00x
          268 MB      7150 GB/s     7188 GB/s    1.01x
          403 MB      6023 GB/s     7325 GB/s    1.22x
          537 MB      6035 GB/s     7394 GB/s    1.23x
          805 MB      6139 GB/s     6306 GB/s    1.03x

The input footprint inside that band is 201-268 MB -- half the traffic, since
reads and writes are equal -- which brackets the MI350X's 256 MB last-level
cache. Below it the input fits even with the write stream polluting the cache;
above it the input cannot fit whatever you do; right at the boundary, evicting
the write stream is what keeps the read stream resident. That is a hypothesis
consistent with the data, not an instrumented result.

Net: the hint is worth nothing at the shape you would naturally tune on, and 22%
two shapes over. A single-shape benchmark would have thrown it away.
"""

from functools import lru_cache

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx

from flykernels.relu.common import FX_DTYPE

NAME = "v5_nontemporal"
SUMMARY = "buffer atoms with non-temporal cache hints"
IMPLEMENTED = True

BLOCK_THREADS = 128
MAX_COPY_BITS = 128

CACHED = 0
NONTEMPORAL = 2

# Both chosen by measurement, see the module docstring.
NT_LOAD = CACHED
NT_STORE = NONTEMPORAL


def pick_vec_width(numel: int, elem_bits: int) -> int:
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
    def relu_kernel(X: fx.Tensor, Y: fx.Tensor):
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

        rX = fx.make_rmem_tensor(vec, elem_ty)
        rY = fx.make_rmem_tensor(vec, elem_ty)

        fx.copy_atom_call(load_atom, fx.slice(eX, (None, tid)), rX)

        x = fx.memref_load_vec(rX)
        fx.memref_store_vec(x.maximumf(fx.full_like(x, 0.0)), rY)

        fx.copy_atom_call(store_atom, rY, fx.slice(eY, (None, tid)))

    @flyc.jit
    def relu_launch(X: fx.Tensor, Y: fx.Tensor, stream: fx.Stream = fx.Stream(None)):
        numel = X.shape.unpack()
        grid_x = (numel + tile_elems - 1) // tile_elems
        relu_kernel(X, Y).launch(grid=(grid_x, 1, 1), block=(block_threads, 1, 1), stream=stream)

    return relu_launch


def relu_into(x: torch.Tensor, out: torch.Tensor, stream) -> None:
    vec = pick_vec_width(x.numel(), FX_DTYPE[x.dtype].width)
    _build(x.dtype, vec)(x.view(-1), out.view(-1), stream=stream)
