"""Tests for ctd_processing.variables.model."""

import numpy as np

from ctd_processing.variables.model import (
    CFMetadata,
    DerivedVariable,
    MetadataVariable,
    RawVariable,
    resolve,
)

_META = CFMetadata(units="1", long_name="Toy")


def _raw(name: str) -> RawVariable:
    """Build a toy raw variable."""
    return RawVariable(
        name=name,
        cf_metadata=_META,
        source_name=name,
        source_units=frozenset({"1"}),
    )


def _derived(name: str, *dependencies) -> DerivedVariable:
    """Build a toy derived variable that sums its dependencies."""
    return DerivedVariable(
        name=name,
        cf_metadata=_META,
        compute=lambda *values: np.sum(values, axis=0),
        dependencies=tuple(dependencies),
    )


def test_cf_metadata_to_attrs_omits_missing_standard_name() -> None:
    """A None standard_name is left out of the attribute dict."""
    assert CFMetadata("m", "Height").to_attrs() == {
        "units": "m",
        "long_name": "Height",
    }
    assert CFMetadata("m", "Height", "height").to_attrs() == {
        "units": "m",
        "long_name": "Height",
        "standard_name": "height",
    }


def test_raw_and_metadata_variables_have_no_dependencies() -> None:
    """Raw and metadata variables are leaves of the graph."""
    assert _raw("x").dependencies == ()
    assert MetadataVariable("lat", _META).dependencies == ()


def test_variables_are_hashable_values() -> None:
    """Equal definitions compare and hash equal; usable as dict keys."""
    assert _raw("x") == _raw("x")
    assert hash(_raw("x")) == hash(_raw("x"))
    x = _raw("x")
    a = _derived("a", x)
    assert {a: 1}[a] == 1


def test_resolve_orders_dependencies_first_and_deduplicates() -> None:
    """A diamond is visited once, each node after its dependencies."""
    x = _raw("x")
    y = _raw("y")
    a = _derived("a", x, y)
    b = _derived("b", a, x)
    c = _derived("c", a, y)

    order = resolve([b, c])

    assert [v.name for v in order] == ["x", "y", "a", "b", "c"]


def test_resolve_omits_unreachable_variables() -> None:
    """Only the requested outputs and their dependencies are returned."""
    x = _raw("x")
    a = _derived("a", x)
    _derived("unused", a)

    assert resolve([a]) == (x, a)


def test_resolve_of_nothing_is_empty() -> None:
    """No outputs means nothing to compute."""
    assert resolve([]) == ()


def test_reprs_are_short_and_do_not_recurse() -> None:
    """Reprs name dependencies rather than dumping the whole subtree."""
    x = _raw("x")
    a = _derived("a", x)
    b = _derived("b", a)

    assert repr(b) == "DerivedVariable(name='b', dependencies=('a',))"
    assert repr(x) == "RawVariable(name='x', source_name='x')"
    assert str(b) == "b [1]"
    assert str(_META) == "Toy [1]"
