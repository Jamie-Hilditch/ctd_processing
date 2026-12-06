"""Generic building blocks for the variable catalog.

A *variable* is a named physical quantity together with its CF metadata
and the other variables it is computed from. Four kinds exist:

- `RawVariable`: measured directly by an RBR sensor and read from a
  ``.rsk`` file. Never computed, so it has no dependencies.
- `MetadataVariable`: a single scalar value per dataset (e.g. latitude),
  stored in `Dataset.metadata` rather than as a channel. No dependencies.
- `DerivedVariable`: computed from other variables by a function.
- `MaybeRawVariable`: a quantity that is either read from the ``.rsk``
  file or derived, depending on the configuration -- e.g. dissolved oxygen
  concentration, which an optode may log itself or which may be derived
  from a logged saturation. It pairs a `RawVariable` and a
  `DerivedVariable` sharing its name and CF metadata (its *components*).
  Which one applies is decided per deployment, as a `Sources` mapping,
  when the settings are resolved.

Every kind satisfies the structural `Variable` protocol (`name`,
`dependencies`, `cf_metadata`), so code that only needs those three
properties never has to care which kind it holds.

All four are frozen dataclasses, which makes them hashable values that can
be used directly as dictionary keys. Because a frozen object can only refer
to objects that already existed when it was created, the dependency graph
can never contain a cycle. This is why a `MaybeRawVariable`'s derived
component depends on another `MaybeRawVariable`'s *raw component* (e.g.
oxygen concentration is derived from the measured saturation), never on
the `MaybeRawVariable` itself: two read-or-derive variables derived from
each other could otherwise not both be constructed. Variables outside such
a pair depend on the `MaybeRawVariable`, so they work whichever component
applies.

This module is generic: it knows nothing about RBR instruments or TEOS-10.
The concrete variables live in `ctd_processing.variables.catalog`.
"""

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy.typing as npt

__all__ = [
    "CFMetadata",
    "ChannelVariable",
    "DerivedVariable",
    "MaybeRawVariable",
    "MetadataVariable",
    "RawVariable",
    "ReadableVariable",
    "Sources",
    "UnsatisfiedDependency",
    "Variable",
    "owners",
    "raw_source",
    "resolve",
]


@dataclass(frozen=True)
class CFMetadata:
    """CF Metadata Conventions attributes describing one variable.

    Attributes
    ----------
    units : str
        UDUNITS-compatible units string, e.g. ``"degree_C"``.
    long_name : str
        Human-readable description of the variable.
    standard_name : str or None
        CF Standard Name, or ``None`` when no standard name applies (a
        standard name cannot be invented). Optional; defaults to ``None``.
    """

    units: str
    long_name: str
    standard_name: str | None = None

    def __repr__(self) -> str:
        """Unambiguous representation listing every field.

        Returns
        -------
        str
            E.g. ``"CFMetadata(units='m', long_name='Height',
            standard_name='height')"``.
        """
        return (
            f"{type(self).__name__}(units={self.units!r}, "
            f"long_name={self.long_name!r}, "
            f"standard_name={self.standard_name!r})"
        )

    def __str__(self) -> str:
        """Concise, human-readable summary.

        Returns
        -------
        str
            E.g. ``"Height [m]"``.
        """
        return f"{self.long_name} [{self.units}]"

    def to_attrs(self) -> dict[str, str]:
        """Return these fields as a netCDF/xarray attribute dict.

        Returns
        -------
        dict[str, str]
            ``units`` and ``long_name``, plus ``standard_name`` only when it
            is not ``None`` (netCDF attributes cannot be null).
        """
        attrs = {"units": self.units, "long_name": self.long_name}
        if self.standard_name is not None:
            attrs["standard_name"] = self.standard_name
        return attrs


class Variable(Protocol):
    """Structural interface shared by every kind of variable.

    `RawVariable`, `MetadataVariable` and `DerivedVariable` all satisfy this
    protocol without inheriting from it.
    """

    @property
    def name(self) -> str:
        """The variable's name, unique across the catalog.

        Used as the variable's name in output files and as its key in the
        configuration file.
        """
        ...

    @property
    def dependencies(self) -> tuple["Variable", ...]:
        """The variables this one is computed from, in argument order."""
        ...

    @property
    def cf_metadata(self) -> CFMetadata:
        """The variable's CF metadata."""
        ...


@dataclass(frozen=True)
class RawVariable:
    """A quantity measured directly by an RBR sensor.

    Attributes
    ----------
    name : str
        Catalog name, unique across every variable.
    cf_metadata : CFMetadata
        CF metadata. `cf_metadata.units` is the CF spelling of the units
        the instrument records in.
    source_name : str
        The pyrsktools channel ``longName`` this variable is read from,
        e.g. ``"conductivity"``.
    source_units : frozenset[str]
        Every spelling of the units an ``.rsk`` file may use for this
        channel (e.g. ``{"°C", "Degrees_C"}``). A channel recorded in any
        other units is rejected when the file is read, since the data would
        not match `cf_metadata.units`.
    """

    name: str
    cf_metadata: CFMetadata
    source_name: str
    source_units: frozenset[str]

    def __repr__(self) -> str:
        """Unambiguous representation.

        Returns
        -------
        str
            E.g. ``"RawVariable(name='temperature',
            source_name='temperature')"``.
        """
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"source_name={self.source_name!r})"
        )

    def __str__(self) -> str:
        """Concise, human-readable summary.

        Returns
        -------
        str
            E.g. ``"temperature [degree_C]"``.
        """
        return f"{self.name} [{self.cf_metadata.units}]"

    @property
    def dependencies(self) -> tuple[()]:
        """A raw variable is measured, never computed.

        Returns
        -------
        tuple[()]
            Always the empty tuple.
        """
        return ()


@dataclass(frozen=True)
class MetadataVariable:
    """A single scalar value per dataset, stored in `Dataset.metadata`.

    Attributes
    ----------
    name : str
        Catalog name, unique across every variable. Also the key the value
        is stored under in `Dataset.metadata`.
    cf_metadata : CFMetadata
        CF metadata.
    """

    name: str
    cf_metadata: CFMetadata

    def __repr__(self) -> str:
        """Unambiguous representation.

        Returns
        -------
        str
            E.g. ``"MetadataVariable(name='latitude')"``.
        """
        return f"{type(self).__name__}(name={self.name!r})"

    def __str__(self) -> str:
        """Concise, human-readable summary.

        Returns
        -------
        str
            E.g. ``"latitude [degrees_north]"``.
        """
        return f"{self.name} [{self.cf_metadata.units}]"

    @property
    def dependencies(self) -> tuple[()]:
        """A metadata variable is supplied, never computed.

        Returns
        -------
        tuple[()]
            Always the empty tuple.
        """
        return ()


@dataclass(frozen=True)
class DerivedVariable:
    """A quantity computed from other variables.

    Attributes
    ----------
    name : str
        Catalog name, unique across every variable.
    cf_metadata : CFMetadata
        CF metadata.
    compute : Callable[..., numpy.typing.NDArray]
        Computes this variable for one dataset. It is called with each
        dependency's value as a positional argument, in `dependencies`
        order: a channel's data array for a raw or derived dependency, the
        scalar for a metadata dependency.
    dependencies : tuple[Variable, ...]
        The variables `compute` takes, in argument order.
    """

    name: str
    cf_metadata: CFMetadata
    compute: Callable[..., npt.NDArray[Any]]
    dependencies: tuple[Variable, ...]

    def __repr__(self) -> str:
        """Unambiguous representation, naming dependencies without recursing.

        Returns
        -------
        str
            E.g. ``"DerivedVariable(name='z', dependencies=('sea_pressure',
            'latitude'))"``.
        """
        names = tuple(dependency.name for dependency in self.dependencies)
        return (
            f"{type(self).__name__}(name={self.name!r}, dependencies={names!r})"
        )

    def __str__(self) -> str:
        """Concise, human-readable summary.

        Returns
        -------
        str
            E.g. ``"z [m]"``.
        """
        return f"{self.name} [{self.cf_metadata.units}]"


@dataclass(frozen=True)
class MaybeRawVariable:
    """A quantity that is either read from the ``.rsk`` file or derived.

    Which component applies is not a property of the variable but of the
    configuration: see `Sources` and `resolve`. A `Dataset` channel holding
    this quantity is always keyed by the `MaybeRawVariable` itself, never by
    a component, so files, readers and per-channel settings see one
    variable per name however it was obtained.

    Attributes
    ----------
    raw : RawVariable
        How to read the quantity from a ``.rsk`` file.
    derived : DerivedVariable
        How to compute it instead. Its dependencies may include another
        `MaybeRawVariable`'s raw component, never a `MaybeRawVariable`
        (see the module docstring).

    Raises
    ------
    ValueError
        If `raw` and `derived` differ in name or CF metadata.
    """

    raw: RawVariable
    derived: DerivedVariable

    def __post_init__(self) -> None:
        """Check that both components describe the same quantity.

        Raises
        ------
        ValueError
            If `raw` and `derived` differ in name or CF metadata.
        """
        if self.raw.name != self.derived.name:
            raise ValueError(
                f"MaybeRawVariable components disagree on name: "
                f"{self.raw.name!r} vs {self.derived.name!r}."
            )
        if self.raw.cf_metadata != self.derived.cf_metadata:
            raise ValueError(
                f"MaybeRawVariable {self.raw.name!r} components disagree on "
                f"CF metadata: {self.raw.cf_metadata!r} vs "
                f"{self.derived.cf_metadata!r}."
            )

    def __repr__(self) -> str:
        """Unambiguous representation.

        Returns
        -------
        str
            E.g. ``"MaybeRawVariable(name='dissolved_oxygen_concentration',
            source_name='dissolved_o2_concentration')"``.
        """
        return (
            f"{type(self).__name__}(name={self.name!r}, "
            f"source_name={self.raw.source_name!r})"
        )

    def __str__(self) -> str:
        """Concise, human-readable summary.

        Returns
        -------
        str
            E.g. ``"dissolved_oxygen_concentration [umol L-1]"``.
        """
        return f"{self.name} [{self.cf_metadata.units}]"

    @property
    def name(self) -> str:
        """The shared name of both components.

        Returns
        -------
        str
            ``raw.name`` (equal to ``derived.name``).
        """
        return self.raw.name

    @property
    def cf_metadata(self) -> CFMetadata:
        """The shared CF metadata of both components.

        Returns
        -------
        CFMetadata
            ``raw.cf_metadata`` (equal to ``derived.cf_metadata``).
        """
        return self.raw.cf_metadata

    @property
    def dependencies(self) -> tuple[()]:
        """Unresolved: the dependencies depend on which component applies.

        `resolve` never uses this; it expands a `MaybeRawVariable` through
        the component its `sources` select.

        Returns
        -------
        tuple[()]
            Always the empty tuple.
        """
        return ()


type ChannelVariable = RawVariable | DerivedVariable | MaybeRawVariable
"""The kinds of variable that can be stored as a `Dataset` channel.

A `MaybeRawVariable`'s components are never channel keys; the
`MaybeRawVariable` itself is.
"""

type ReadableVariable = RawVariable | MaybeRawVariable
"""The kinds of variable that can be read from a ``.rsk`` file."""

type Sources = Mapping[MaybeRawVariable, RawVariable | DerivedVariable | None]
"""Which component applies to each `MaybeRawVariable`.

``None`` means the variable is skipped: neither read nor derived.
"""


class UnsatisfiedDependency(ValueError):
    """A variable is needed but its `Sources` entry cannot provide it.

    Parameters
    ----------
    variable : MaybeRawVariable
        The read-or-derive variable that cannot be provided.
    reason : str
        Why, e.g. ``"it is skipped"``.

    Attributes
    ----------
    variable : MaybeRawVariable
        As given.
    reason : str
        As given.
    """

    def __init__(self, variable: MaybeRawVariable, reason: str) -> None:
        self.variable = variable
        self.reason = reason
        super().__init__(f"{variable.name} is needed but {reason}.")

    def __repr__(self) -> str:
        """Unambiguous representation.

        Returns
        -------
        str
            E.g. ``"UnsatisfiedDependency(
            variable='dissolved_oxygen_saturation', reason='it is skipped')"``.
        """
        return (
            f"{type(self).__name__}(variable={self.variable.name!r}, "
            f"reason={self.reason!r})"
        )

    def __str__(self) -> str:
        """Concise, human-readable message.

        Returns
        -------
        str
            E.g. ``"dissolved_oxygen_saturation is needed but it is
            skipped."``.
        """
        return f"{self.variable.name} is needed but {self.reason}."


def raw_source(variable: ReadableVariable) -> RawVariable:
    """Return how `variable` is read from a ``.rsk`` file.

    Parameters
    ----------
    variable : ReadableVariable
        A raw variable, or a read-or-derive variable.

    Returns
    -------
    RawVariable
        `variable` itself, or its raw component.
    """
    if isinstance(variable, MaybeRawVariable):
        return variable.raw
    return variable


def owners(sources: Sources) -> Mapping[Variable, MaybeRawVariable]:
    """Map each component of the variables in `sources` to its owner.

    Parameters
    ----------
    sources : Sources
        Resolved sources, one entry per `MaybeRawVariable`.

    Returns
    -------
    Mapping[Variable, MaybeRawVariable]
        Both the raw and the derived component of every key of `sources`,
        mapped to that key.
    """
    mapping: dict[Variable, MaybeRawVariable] = {}
    for variable in sources:
        mapping[variable.raw] = variable
        mapping[variable.derived] = variable
    return mapping


def _never_available(variable: Variable) -> bool:
    """Treat no variable as already available.

    Parameters
    ----------
    variable : Variable
        Ignored.

    Returns
    -------
    bool
        Always ``False``.
    """
    return False


def _maybe_dependencies(
    variable: MaybeRawVariable, sources: Sources
) -> tuple[Variable, ...]:
    """Return `variable`'s dependencies under its selected component.

    Parameters
    ----------
    variable : MaybeRawVariable
        The read-or-derive variable.
    sources : Sources
        Resolved sources.

    Returns
    -------
    tuple[Variable, ...]
        The derived component's dependencies if it is selected; ``()`` if
        the raw component is.

    Raises
    ------
    UnsatisfiedDependency
        If `variable` is skipped or missing from `sources`.
    """
    if variable not in sources:
        raise UnsatisfiedDependency(variable, "it has no resolved source")
    source = sources[variable]
    if source is None:
        raise UnsatisfiedDependency(variable, "it is skipped")
    return source.dependencies


def resolve(
    outputs: Iterable[Variable],
    available: Callable[[Variable], bool] = _never_available,
    sources: Sources | None = None,
) -> tuple[Variable, ...]:
    """Order every variable needed to compute `outputs`.

    Walks the dependency graph depth-first and returns each variable after
    all of its dependencies. A variable reachable along several paths (e.g.
    absolute salinity, which feeds conservative temperature and most later
    quantities) appears once. Variables `outputs` does not depend on are
    left out.

    Parameters
    ----------
    outputs : Iterable[Variable]
        The variables wanted.
    available : Callable[[Variable], bool], optional
        Reports whether a variable's value is already available, so need
        not be computed. An available variable is still returned, but its
        own dependencies are not walked (unless something else needs
        them). Optional; by default nothing is available, so every
        transitive dependency is returned.
    sources : Sources or None, optional
        Which component applies to each `MaybeRawVariable`. A
        `MaybeRawVariable` whose source is its derived component (and that
        is not `available`) is expanded through that component's
        dependencies; one whose source is its raw component is a leaf. A
        component reached as a dependency (e.g. a derived component's
        dependency on another variable's raw component) is replaced by its
        owner. Optional; defaults to ``None``, meaning no
        `MaybeRawVariable` may be reached.

    Returns
    -------
    tuple[Variable, ...]
        Every variable in `outputs` and all of their transitive
        dependencies, each after its own dependencies. A `MaybeRawVariable`
        appears as itself, never as a component. The order is
        deterministic: dependencies are visited in declaration order, then
        `outputs` in the order given.

    Raises
    ------
    UnsatisfiedDependency
        If a `MaybeRawVariable` is reached that is not `available` and
        whose source is ``None`` (skipped) or missing from `sources`, or if
        a raw component is reached whose owner's source is not that raw
        component -- a value can only be derived from a measured one.
    """
    sources = sources or {}
    owner_of = owners(sources)
    ordered: dict[Variable, None] = {}

    def visit(variable: Variable) -> None:
        owner = owner_of.get(variable)
        if owner is not None:
            if sources[owner] is not variable:
                raise UnsatisfiedDependency(
                    owner, f"it is not read as a raw channel ({variable!r})"
                )
            variable = owner
        if variable in ordered:
            return
        if not available(variable):
            if isinstance(variable, MaybeRawVariable):
                for dependency in _maybe_dependencies(variable, sources):
                    visit(dependency)
            else:
                for dependency in variable.dependencies:
                    visit(dependency)
        ordered[variable] = None

    for output in outputs:
        visit(output)
    return tuple(ordered)
