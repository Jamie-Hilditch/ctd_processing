"""Generic building blocks for the variable catalog.

A *variable* is a named physical quantity together with its CF metadata
and the other variables it is computed from. Three kinds exist:

- `RawVariable`: measured directly by an RBR sensor and read from a
  ``.rsk`` file. Never computed, so it has no dependencies.
- `MetadataVariable`: a single scalar value per dataset (e.g. latitude),
  stored in `Dataset.metadata` rather than as a channel. No dependencies.
- `DerivedVariable`: computed from other variables by a function.

Every kind satisfies the structural `Variable` protocol (`name`,
`dependencies`, `cf_metadata`), so code that only needs those three
properties never has to care which kind it holds.

All three are frozen dataclasses, which makes them hashable values that can
be used directly as dictionary keys. Because a frozen object can only refer
to objects that already existed when it was created, the dependency graph
can never contain a cycle.

This module is generic: it knows nothing about RBR instruments or TEOS-10.
The concrete variables live in `ctd_processing.variables.catalog`.
"""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol

import numpy.typing as npt

__all__ = [
    "CFMetadata",
    "ChannelVariable",
    "DerivedVariable",
    "MetadataVariable",
    "RawVariable",
    "Variable",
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


type ChannelVariable = RawVariable | DerivedVariable
"""The kinds of variable that can be stored as a `Dataset` channel."""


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


def resolve(
    outputs: Iterable[Variable],
    available: Callable[[Variable], bool] = _never_available,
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

    Returns
    -------
    tuple[Variable, ...]
        Every variable in `outputs` and all of their transitive
        dependencies, each after its own dependencies. The order is
        deterministic: dependencies are visited in declaration order, then
        `outputs` in the order given.
    """
    ordered: dict[Variable, None] = {}

    def visit(variable: Variable) -> None:
        if variable in ordered:
            return
        if not available(variable):
            for dependency in variable.dependencies:
                visit(dependency)
        ordered[variable] = None

    for output in outputs:
        visit(output)
    return tuple(ordered)
