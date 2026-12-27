"""Every public name explains itself. The API reference is built from these docstrings."""

from __future__ import annotations

import importlib
import inspect
from collections.abc import Iterator
from typing import get_origin

import pytest

MODULES = ["signal_gating", "signal_gating.llm", "signal_gating.policy", "signal_gating.security"]


def undocumented(module_name: str) -> Iterator[str]:
    module = importlib.import_module(module_name)
    own = [k for k, v in vars(module).items() if getattr(v, "__module__", "") == module_name]
    for name in getattr(module, "__all__", [name for name in own if name[0] != "_"]):
        value = getattr(module, name)
        if get_origin(value) is not None:  # A type alias, which cannot have a docstring.
            continue
        if not inspect.isclass(value):
            if inspect.isfunction(value) and not value.__doc__:
                yield name
            continue
        written = vars(value).get("__doc__") or ""
        if not written or written.startswith(f"{name}("):  # A dataclass writes its signature.
            yield name
        for member, raw in vars(value).items():
            function = raw.fget if isinstance(raw, property) else getattr(raw, "__func__", raw)
            if member[0] != "_" and inspect.isfunction(function) and not function.__doc__:
                yield f"{name}.{member}"


@pytest.mark.parametrize("module_name", MODULES)
def test_every_public_name_has_a_docstring(module_name: str) -> None:
    assert list(undocumented(module_name)) == []
