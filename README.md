# flykernels

GPU kernels written in [FlyDSL](https://github.com/ROCm/FlyDSL) — AMD's Python DSL
and MLIR stack for authoring kernels with explicit layout algebra — each built as
a ladder of versions, naive → tuned, all kept runnable so the steps stay
comparable.

The rule for every kernel: **write it in FlyDSL, then prove it against the
equivalent torch operator.** Correctness first, bit-exact where the op allows,
including a guard region that catches out-of-bounds writes an output comparison
cannot see. Bandwidth second, side by side with torch.

Companion code to
[**Beating torch.relu with FlyDSL**](https://indianspeedster.github.io/blog/flydsl-relu-kernel-ladder),
which walks the ReLU ladder rung by rung and explains what each step was worth.

Measured on an **AMD Instinct MI350X VF** (gfx950, CDNA4), ROCm 7.2,
`flydsl` 0.3.0, `torch` 2.13.0+rocm7.2.

> **These are my own measurements, taken on a single machine for my own
> learning.** Nothing in this repository is endorsed, reviewed, or verified by
> AMD, and none of these numbers should be read as official performance claims
> for any AMD product. It is one person's benchmark of one configuration — the
> code is here precisely so you can run it yourself and disagree with me.

## The ReLU ladder

bf16 8192×8192. Peak HBM3E bandwidth on this part is ~8000 GB/s.

| | version | what changed | GB/s | % of peak | vs torch |
| --- | --- | --- | --- | --- | --- |
| v1 | [`v1_naive`](flykernels/relu/v1_naive.py) | one element per thread | 2884 | 36% | 0.43× |
| v2 | [`v2_vectorized`](flykernels/relu/v2_vectorized.py) | 128-bit copy atoms | 6924 | 87% | 1.02× |
| v3 | [`v3_tuned`](flykernels/relu/v3_tuned.py) | swept block size, unroll rejected | 6947 | 87% | 1.03× |
| v4 | [`v4_buffer`](flykernels/relu/v4_buffer.py) | hardware bounds checking | 7190 | 90% | 1.06× |
| v5 | [`v5_nontemporal`](flykernels/relu/v5_nontemporal.py) | non-temporal stores | **7221** | **90%** | **1.07×** |
| | `torch.relu` | | 6762 | 85% | — |

v5 reads as noise here and is worth 22% at 16384×8192, where the working set
straddles the 256 MB last-level cache. Every module's docstring carries its own
measurements and reasoning; the negative results are documented as carefully as
the wins.

Treat the "% of peak" column as a lower bound on how good these are. It divides
by the HBM3E datasheet figure, and no kernel reaches a datasheet figure —
[`flykernels/peak.py`](flykernels/peak.py) measures what the machine will
actually give you, so the ladder can be scored against that instead.

## Layout

```
flykernels/
  relu/               one module per version
    common.py         dtype maps, validation, allocation  (plumbing, not the kernel)
    _template.py      copy this to add a version
    v1_naive.py       ... through v5_nontemporal.py
  bench.py            timing / bandwidth / dispatch-overhead helpers
  checks.py           guard-region helpers for catching OOB writes
  peak.py             pure-copy kernel: what the machine can actually do
tests/                correctness vs the torch operator, swept over every version
bench/                performance vs the torch operator, one column per version
```

Auto-discovery picks up any `v*.py` in a kernel directory; there is no registry
to edit. Tests and benchmarks pick it up too, so earlier rungs stay around as
baselines instead of being overwritten.

## Running it

Requires a ROCm GPU with `flydsl` and a ROCm build of `torch` installed.

```bash
pytest tests/ -q                        # every version, every shape
pytest tests/ -q -k v1                  # one version
pytest tests/ -q -k out_of_bounds       # just the guard-region tests

python bench/bench_relu.py              # all versions vs torch, all dtypes
python bench/bench_relu.py --dtype bf16 --iters 200
python bench/sweep_relu.py              # working-set and launch-geometry sweeps
python bench/bench_copy.py              # the machine's real ceiling — run this first
```

`bench_copy.py` brackets the achievable bandwidth with a read-only, a
write-only and two copy measurements, then reports the ReLU ladder's best as a
fraction of the copy peak rather than of the datasheet number. Copy is the right
reference because ReLU's 1:1 read:write mix pays for DRAM bus turnaround and a
read-only kernel does not.

The first run of any kernel JIT-compiles it (a few seconds); results cache in
`~/.flydsl/cache`. `FLYDSL_RUNTIME_ENABLE_CACHE=0` disables that,
`FLYDSL_DUMP_IR=1` dumps MLIR at each pass.

## Notes carried forward

Hard-won facts that apply beyond the first kernel:

- **Test the memory outside the tensor, not just the tensor.** Allocate a guard
  region past the output, fill it with a sentinel, assert it survives. A
  correctness check on the output alone passes happily while a kernel writes
  past the end (`flykernels/checks.py`).
- **The predication idiom in
  [`examples/01-vectorAdd.py`](https://github.com/ROCm/FlyDSL/blob/main/examples/01-vectorAdd.py)
  is broken in flydsl 0.3.0** and silently writes out of bounds. Coordinate
  tensors from `make_identity_layout` do not tile correctly under
  `flat_divide`.
- **Copy predicates are per atom, not per element.** A 128-bit atom that is half
  in bounds still moves all its elements, so the vector width has to divide the
  extent.
- **`fx.rocdl.make_buffer_tensor` defaults to `max_size=True`**, a descriptor
  spanning all of memory — which checks nothing. Hardware bounds checking needs
  `max_size=False`, and even then a straddling access is dropped entirely rather
  than partially serviced.
- **`@flyc.jit` costs ~25 µs of host time per call** (torch: ~4 µs). Anything
  with less GPU work than that is launch-bound; a wall-clock comparison against
  torch on a small tensor is measuring dispatch, not the kernel.
- **`fx.printf` from many lanes interleaves into garbage.** To inspect
  per-thread values, write them into a tile-aligned tensor *unpredicated* and
  read them back on the host.
- **Use `maximumf`, not `maxnumf`.** The first propagates NaN, matching torch;
  the second returns the non-NaN operand.
