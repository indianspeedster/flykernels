"""Template for a new ReLU version. Copy to ``vN_something.py`` and fill in.

Auto-discovery picks up any ``v*.py`` in this package, so a copy is all it takes
to add a rung to the ladder — no registry edit needed. Files starting with ``_``
are ignored.

Contract each version module must satisfy:

    NAME         str   short label, shown in test ids and benchmark rows
    SUMMARY      str   one line: what this version does differently
    IMPLEMENTED  bool  flip to True when it runs; tests skip it until then
    relu_into(x, out, stream) -> None
                       write relu(x) into out. Both are contiguous, same shape
                       and dtype, already validated, guaranteed not to alias.
"""

import torch

import flydsl.compiler as flyc  # noqa: F401
import flydsl.expr as fx  # noqa: F401
from flykernels.relu.common import ATOM, FX_DTYPE  # noqa: F401

NAME = "template"
SUMMARY = "describe the change vs the previous version"
IMPLEMENTED = False


def relu_into(x: torch.Tensor, out: torch.Tensor, stream) -> None:
    raise NotImplementedError(NAME)
