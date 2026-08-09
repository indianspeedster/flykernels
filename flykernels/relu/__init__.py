"""ReLU — challenge 01. One module per version, from naive to tuned.

Versions are auto-discovered: any ``v*.py`` in this package that defines the
module contract (see ``_template.py``) shows up in ``VERSIONS``, ordered by
filename. Copy ``_template.py`` to ``v2_something.py`` and it is picked up with
no registry edit.

    from flykernels.relu import relu, VERSIONS, implemented

    relu(x)                  # newest implemented version
    relu(x, version="v1")    # a specific one
"""

import importlib
import pkgutil

import torch

from flykernels.relu.common import resolve_stream, validate


def _discover():
    versions = {}
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda i: i.name):
        if not info.name.startswith("v"):
            continue
        mod = importlib.import_module(f"{__name__}.{info.name}")
        if not hasattr(mod, "relu_into"):
            continue
        versions[getattr(mod, "NAME", info.name)] = mod
    return versions


VERSIONS = _discover()


def implemented() -> dict:
    """Versions whose IMPLEMENTED flag is set, in ladder order."""
    return {name: mod for name, mod in VERSIONS.items() if getattr(mod, "IMPLEMENTED", False)}


def latest() -> str:
    done = implemented()
    if not done:
        raise NotImplementedError(
            "no ReLU version is implemented yet — write one in flykernels/relu/ " "and set IMPLEMENTED = True"
        )
    return list(done)[-1]


def relu(x: torch.Tensor, out: torch.Tensor | None = None, version: str | None = None, stream=None):
    """FlyDSL ReLU. Drop-in for ``torch.relu`` on contiguous GPU tensors."""
    # Validate before resolving the version, so bad arguments are rejected the
    # same way whether or not anything is implemented yet.
    out = validate(x, out)

    name = latest() if version is None else version
    if name not in VERSIONS:
        raise KeyError(f"unknown version {name!r}; have {list(VERSIONS)}")

    VERSIONS[name].relu_into(x, out, resolve_stream(stream))
    return out
