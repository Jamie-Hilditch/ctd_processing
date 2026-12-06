"""Tests for ctd_processing.variables.model."""

import numpy as np
import pytest

from ctd_processing.variables.model import (
    CFMetadata,
    DerivedVariable,
    MaybeRawVariable,
    MetadataVariable,
    RawVariable,
    UnsatisfiedDependency,
    owners,
    raw_source,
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


# ---------------------------------------------------------------------------
# MaybeRawVariable.
# ---------------------------------------------------------------------------


def _pair() -> tuple[MaybeRawVariable, MaybeRawVariable]:
    """Build two read-or-derive variables, each derived from the other's raw."""
    p_raw, q_raw = _raw("p"), _raw("q")
    p = MaybeRawVariable(raw=p_raw, derived=_derived("p", q_raw))
    q = MaybeRawVariable(raw=q_raw, derived=_derived("q", p_raw))
    return p, q


def test_maybe_raw_variable_rejects_mismatched_components() -> None:
    """Both components must share name and CF metadata."""
    with pytest.raises(ValueError, match="name"):
        MaybeRawVariable(raw=_raw("p"), derived=_derived("q"))
    other = RawVariable(
        name="p",
        cf_metadata=CFMetadata(units="m", long_name="Toy"),
        source_name="p",
        source_units=frozenset(),
    )
    with pytest.raises(ValueError, match="CF metadata"):
        MaybeRawVariable(raw=other, derived=_derived("p"))


def test_maybe_raw_variable_delegates_and_is_unresolved() -> None:
    """name/cf_metadata come from the components; dependencies are ()."""
    p, _ = _pair()
    assert p.name == "p"
    assert p.cf_metadata is _META
    assert p.dependencies == ()
    assert raw_source(p) is p.raw
    assert repr(p) == "MaybeRawVariable(name='p', source_name='p')"
    assert str(p) == "p [1]"


def test_owners_maps_both_components() -> None:
    """`owners` maps each component back to its MaybeRawVariable."""
    p, q = _pair()
    mapping = owners({p: p.raw, q: None})
    assert mapping == {p.raw: p, p.derived: p, q.raw: q, q.derived: q}


def test_resolve_raw_source_is_a_leaf() -> None:
    """A read-or-derive variable read raw has no dependencies to walk."""
    p, q = _pair()
    e = _derived("e", p)
    assert resolve([e], sources={p: p.raw, q: None}) == (p, e)


def test_resolve_derived_source_expands_through_owner() -> None:
    """A derived source walks its dependencies, mapping raw components."""
    p, q = _pair()
    e = _derived("e", p)
    plan = resolve([e], sources={p: p.derived, q: q.raw})
    assert plan == (q, p, e)
    assert p.raw not in plan and q.raw not in plan


def test_resolve_available_derived_source_is_a_leaf() -> None:
    """An already-present derived source is not expanded."""
    p, q = _pair()
    plan = resolve(
        [p], available=lambda v: v is p, sources={p: p.derived, q: None}
    )
    assert plan == (p,)


@pytest.mark.parametrize("case", ["skipped", "missing", "both-derived"])
def test_resolve_unsatisfied_read_or_derive_raises(case: str) -> None:
    """Skipped, unresolved, or derived-from-derived cannot be provided."""
    p, q = _pair()
    sources = {
        "skipped": {p: None, q: q.raw},
        "missing": {q: q.raw},
        "both-derived": {p: p.derived, q: q.derived},
    }[case]
    with pytest.raises(UnsatisfiedDependency) as excinfo:
        resolve([_derived("e", p)], sources=sources)
    assert excinfo.value.variable in (p, q)
