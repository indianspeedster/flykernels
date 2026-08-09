"""Correctness of every implemented ReLU version against ``torch.relu``.

Each test runs once per version whose ``IMPLEMENTED`` flag is set, so the suite
grows with the ladder automatically. Versions still stubbed out are skipped.

ReLU is exact — a value is either passed through or replaced by zero — so these
are bit-exact equality checks, not ``allclose``.

    pytest tests/test_relu.py -q
    pytest tests/test_relu.py -q -k v1                # one version
    pytest tests/test_relu.py -q -k out_of_bounds     # just the guard tests
"""

import pytest
import torch

from flykernels.checks import assert_guard_intact, guarded_output
from flykernels.relu import VERSIONS, relu

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a ROCm/CUDA GPU")

DTYPES = [torch.float32, torch.float16, torch.bfloat16]

SHAPES = [
    (1, 1),  # single element
    (1, 7),  # smaller than one 128-bit atom
    (33, 129),  # odd numel: no vector width > 1 divides it
    (8, 128),  # exactly one 256-thread f32 tile at vec=4
    (100, 1000),
    (4096, 4096),
    (1024,),  # 1D
    (2, 3, 128),  # >2D
]

# numel values that do not divide any plausible block tile, so the last block
# always has threads running past the end of the tensor.
RAGGED = [1, 7, 255, 257, 1023, 4257, 100_000, 1_048_577]


def pytest_generate_tests(metafunc):
    """Parametrize any test taking `version` over the implemented versions."""
    if "version" not in metafunc.fixturenames:
        return
    names = list(VERSIONS)
    metafunc.parametrize(
        "version",
        [
            pytest.param(
                n,
                marks=pytest.mark.skipif(
                    not getattr(VERSIONS[n], "IMPLEMENTED", False),
                    reason=f"{n} not implemented yet",
                ),
            )
            for n in names
        ],
    )


def test_at_least_one_version_exists():
    assert VERSIONS, "no ReLU version modules found in flykernels/relu/"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", SHAPES)
def test_matches_torch(version, shape, dtype):
    x = torch.randn(*shape, device="cuda", dtype=dtype)
    got = relu(x, version=version)
    torch.cuda.synchronize()
    assert torch.equal(got, torch.relu(x))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("numel", RAGGED)
def test_does_not_write_out_of_bounds(version, numel, dtype):
    """The kernel must not touch memory past the end of its output.

    This is the test that catches a broken predicate. Checking only the output
    tensor cannot: the in-bounds values come out correct either way.
    """
    x = torch.randn(numel, device="cuda", dtype=dtype)
    out, buf = guarded_output(numel, dtype)

    relu(x, out=out, version=version)
    torch.cuda.synchronize()

    assert torch.equal(out, torch.relu(x))
    assert_guard_intact(buf, numel)


@pytest.mark.parametrize("dtype", DTYPES)
def test_special_values(version, dtype):
    """NaN must propagate (use maximumf, not maxnumf) and -0.0 must become +0.0."""
    x = torch.tensor(
        [float("nan"), float("inf"), float("-inf"), -0.0, 0.0, -1.0, 1.0],
        device="cuda",
        dtype=dtype,
    )
    got, want = relu(x, version=version), torch.relu(x)
    torch.cuda.synchronize()

    assert torch.equal(got.isnan(), want.isnan())
    assert torch.equal(got.nan_to_num(0), want.nan_to_num(0))
    assert torch.equal(got.signbit(), want.signbit())


@pytest.mark.parametrize("dtype", DTYPES)
def test_saturated_inputs(version, dtype):
    """All-negative and all-positive, to catch a predicate that is always off/on."""
    neg = torch.full((64, 512), -3.0, device="cuda", dtype=dtype)
    pos = torch.full((64, 512), 3.0, device="cuda", dtype=dtype)
    assert torch.equal(relu(neg, version=version), torch.zeros_like(neg))
    assert torch.equal(relu(pos, version=version), pos)


def test_leaves_input_untouched(version):
    x = torch.randn(4096, device="cuda")
    before = x.clone()
    relu(x, version=version)
    torch.cuda.synchronize()
    assert torch.equal(x, before)


def test_out_parameter(version):
    x = torch.randn(256, 256, device="cuda")
    out = torch.empty_like(x)
    ret = relu(x, out=out, version=version)
    torch.cuda.synchronize()
    assert ret.data_ptr() == out.data_ptr()
    assert torch.equal(out, torch.relu(x))


def test_rejects_non_contiguous():
    with pytest.raises(ValueError):
        relu(torch.randn(64, 64, device="cuda").t())


def test_rejects_unsupported_dtype():
    with pytest.raises(ValueError):
        relu(torch.randn(64, 64, device="cuda").double())


def test_rejects_aliasing_out():
    x = torch.randn(64, 64, device="cuda")
    with pytest.raises(ValueError):
        relu(x, out=x)
