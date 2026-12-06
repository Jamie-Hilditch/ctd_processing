"""Every variable the package knows about.

Raw, metadata, derived, and read-or-derive (`MaybeRawVariable`) variables.

This module is the single source of truth for each variable's name, CF
metadata, units and (for derived variables) dependencies and compute
function. Nothing else in the package hardcodes any of these.

Raw variables
-------------
A `RawVariable` is declared only for a quantity an RBR sensor measures
directly. Quantities that RBR's Ruskin software or pyrsktools derive and
store in a ``.rsk`` file (salinity, sea pressure, depth, density anomaly,
...) are deliberately **not** raw variables: they are never read from the
file. Where this package can compute one itself it is a `DerivedVariable`
below, recomputed from the (corrected) measured channels. An ``.rsk``
channel with no matching raw variable is skipped when the file is read.

Read-or-derive variables
------------------------
Dissolved oxygen concentration and saturation read-or-derive variables: an
RBR optode logs one or the other, and pyrsktools/Ruskin can derive either
from the other and store the result under the *same* channel name. Each is
read only when declared raw in the configuration, derived only when its
derived-variable flag is on, and otherwise skipped (see
`ctd_processing.config.VariableSettings.sources`). Each derived component
depends on the *other* variable's raw component -- a value is only ever
derived from a measured one.

Both are per unit volume (umol/L, %), matching what the optode logs.
`gsw.O2sol` gives solubility per unit mass (umol/kg), so the conversion
multiplies by potential density, ``(sigma0 + 1000) / 1000`` kg/L: the
density at 0 dbar, since volumetric solubility refers to water at the sea
surface. pyrsktools' Weiss (1970) and Garcia & Gordon (1992) conversions
agree with this to within ~0.1%. RBR saturation is referenced to the same
Garcia & Gordon / Benson & Krause (1984) solubility `gsw.O2sol` fits. One
caveat: an optode that logs concentration has salinity compensation applied
by its firmware (with salinity 35 if it has no CTD), which this package
does not undo.

CF standard names
-----------------
A CF standard name cannot be invented, so `standard_name` is ``None`` for an
uncalibrated raw instrument signal, an instrument-housekeeping value, or a
quantity the CF Standard Name Table has no entry for. Notes on the choices
that needed checking against the CF Standard Name Table:

- ``absolute_pressure`` -> ``sea_water_pressure``, which "includes the
  pressure due to overlying sea water, sea ice, air and any other medium
  that may be present", i.e. absolute pressure. ``sea_pressure`` ->
  ``sea_water_pressure_due_to_sea_water``, which "excludes the pressure due
  to sea ice, air and any other medium".
- A bottom pressure recorder measures pressure at the sea floor, which has
  its own, more precise standard name: ``sea_water_pressure_at_sea_floor``.
- ``dissolved_oxygen_concentration`` ->
  ``mole_concentration_of_dissolved_molecular_oxygen_in_sea_water``. RBR
  reports it in umol/L, a molar per-volume unit compatible with CF's
  canonical ``mol m-3``. Ruled out:
  ``mass_concentration_of_oxygen_in_sea_water`` (mass-based),
  ``moles_of_oxygen_per_unit_mass_in_sea_water`` (per unit mass),
  and the ``_at_saturation``/``preformed_`` variants (different quantities).
- ``dissolved_oxygen_saturation`` ->
  ``fractional_saturation_of_oxygen_in_sea_water``: canonical unit ``1``,
  compatible with RBR's ``%``.
- ``oxygen_per_unit_mass`` -> ``moles_of_oxygen_per_unit_mass_in_sea_water``
  (canonical ``mol kg-1``), the per-mass counterpart of
  ``dissolved_oxygen_concentration``.
- ``density_anomaly`` is ``gsw.sigma0``, potential density anomaly
  referenced to 0 dbar, which is ``sea_water_sigma_theta`` (not
  ``sea_water_sigma_t``, which is referenced to in-situ pressure).
"""

import types
from collections.abc import Mapping
from typing import Any

import gsw
import numpy.typing as npt

from ctd_processing.variables.model import (
    CFMetadata,
    DerivedVariable,
    MaybeRawVariable,
    MetadataVariable,
    RawVariable,
    ReadableVariable,
    Variable,
)

__all__ = [
    "ABSOLUTE_PRESSURE",
    "ABSOLUTE_SALINITY",
    "ATMOSPHERIC_PRESSURE_REFERENCE",
    "BAROMETER_INTERNAL_TEMPERATURE",
    "BAROMETER_PRESSURE",
    "BOTTOM_PRESSURE_RECORDER_INTERNAL_TEMPERATURE",
    "BOTTOM_PRESSURE_RECORDER_PRESSURE",
    "CDOM_FLUORESCENCE",
    "CHLOROPHYLL_FLUORESCENCE",
    "CONDUCTIVITY_CELL_TEMPERATURE",
    "CONSERVATIVE_TEMPERATURE",
    "DENSITY_ANOMALY",
    "DISSOLVED_OXYGEN_CONCENTRATION",
    "DISSOLVED_OXYGEN_CONCENTRATION_DERIVED",
    "DISSOLVED_OXYGEN_CONCENTRATION_RAW",
    "DISSOLVED_OXYGEN_SATURATION",
    "DISSOLVED_OXYGEN_SATURATION_DERIVED",
    "DISSOLVED_OXYGEN_SATURATION_RAW",
    "ELECTRICAL_CONDUCTIVITY",
    "FREEZING_POINT",
    "HALINE_CONTRACTION_COEFFICIENT",
    "LATITUDE",
    "LONGITUDE",
    "MAYBE_RAW_VARIABLES",
    "OPTICAL_BACKSCATTER",
    "OXYGEN_PER_UNIT_MASS",
    "OXYGEN_SOLUBILITY",
    "PHYCOERYTHRIN_FLUORESCENCE",
    "POTENTIAL_TEMPERATURE",
    "PRACTICAL_SALINITY",
    "PRESSURE_GAUGE_TEMPERATURE",
    "RAW_VARIABLES",
    "SEA_PRESSURE",
    "SEA_WATER_DENSITY",
    "SPEED_OF_SOUND",
    "SPICINESS",
    "TEMPERATURE",
    "THERMAL_EXPANSION_COEFFICIENT",
    "VARIABLES",
    "Z",
]

_DEGREES_C = frozenset({"°C", "Degrees_C"})
_COUNTS = frozenset({"counts"})

# ---------------------------------------------------------------------------
# Raw variables: measured by an RBR sensor.
# ---------------------------------------------------------------------------

TEMPERATURE = RawVariable(
    name="temperature",
    cf_metadata=CFMetadata(
        units="degree_C",
        long_name="Sea water temperature",
        standard_name="sea_water_temperature",
    ),
    source_name="temperature",
    source_units=_DEGREES_C,
)
ELECTRICAL_CONDUCTIVITY = RawVariable(
    name="electrical_conductivity",
    cf_metadata=CFMetadata(
        units="mS cm-1",
        long_name="Sea water electrical conductivity",
        standard_name="sea_water_electrical_conductivity",
    ),
    source_name="conductivity",
    source_units=frozenset({"mS/cm"}),
)
ABSOLUTE_PRESSURE = RawVariable(
    name="absolute_pressure",
    cf_metadata=CFMetadata(
        units="dbar",
        long_name="Absolute pressure",
        standard_name="sea_water_pressure",
    ),
    source_name="pressure",
    source_units=frozenset({"dbar"}),
)
CONDUCTIVITY_CELL_TEMPERATURE = RawVariable(
    name="conductivity_cell_temperature",
    cf_metadata=CFMetadata(
        units="degree_C", long_name="Conductivity cell internal temperature"
    ),
    source_name="conductivity_cell_temperature",
    source_units=_DEGREES_C,
)
PRESSURE_GAUGE_TEMPERATURE = RawVariable(
    name="pressure_gauge_temperature",
    cf_metadata=CFMetadata(
        units="degree_C", long_name="Pressure gauge internal temperature"
    ),
    source_name="pressure_gauge_temperature",
    source_units=_DEGREES_C,
)
BOTTOM_PRESSURE_RECORDER_PRESSURE = RawVariable(
    name="bottom_pressure_recorder_pressure",
    cf_metadata=CFMetadata(
        units="dbar",
        long_name="Bottom pressure recorder pressure",
        standard_name="sea_water_pressure_at_sea_floor",
    ),
    source_name="bpr_pressure",
    source_units=frozenset({"dbar"}),
)
BOTTOM_PRESSURE_RECORDER_INTERNAL_TEMPERATURE = RawVariable(
    name="bottom_pressure_recorder_internal_temperature",
    cf_metadata=CFMetadata(
        units="degree_C",
        long_name="Bottom pressure recorder internal temperature",
    ),
    source_name="bpr_temperature",
    source_units=_DEGREES_C,
)
# The RBRquartz3 BPR|zero's reference barometer measures the air *inside the
# instrument housing* (the A-zero-A drift reference: a valve periodically
# switches the Digiquartz gauge between seawater and the housing), not the
# ambient atmosphere, so it carries no CF standard_name (``air_pressure``
# would be wrong) and is unrelated to the `ATMOSPHERIC_PRESSURE_REFERENCE`
# used for sea pressure.
BAROMETER_PRESSURE = RawVariable(
    name="barometer_pressure",
    cf_metadata=CFMetadata(
        units="dbar",
        long_name="Reference barometer pressure inside the instrument housing",
    ),
    source_name="barometer_pressure",
    source_units=frozenset({"dbar"}),
)
BAROMETER_INTERNAL_TEMPERATURE = RawVariable(
    name="barometer_internal_temperature",
    cf_metadata=CFMetadata(
        units="degree_C", long_name="Reference barometer internal temperature"
    ),
    source_name="barometer_temperature",
    source_units=_DEGREES_C,
)
_DISSOLVED_OXYGEN_CONCENTRATION_METADATA = CFMetadata(
    units="umol L-1",
    long_name="Dissolved oxygen concentration",
    standard_name=(
        "mole_concentration_of_dissolved_molecular_oxygen_in_sea_water"
    ),
)
_DISSOLVED_OXYGEN_SATURATION_METADATA = CFMetadata(
    units="percent",
    long_name="Dissolved oxygen saturation",
    standard_name="fractional_saturation_of_oxygen_in_sea_water",
)
DISSOLVED_OXYGEN_CONCENTRATION_RAW = RawVariable(
    name="dissolved_oxygen_concentration",
    cf_metadata=_DISSOLVED_OXYGEN_CONCENTRATION_METADATA,
    source_name="dissolved_o2_concentration",
    source_units=frozenset({"µmol/l", "µmol/L", "umol/l", "umol/L"}),
)
DISSOLVED_OXYGEN_SATURATION_RAW = RawVariable(
    name="dissolved_oxygen_saturation",
    cf_metadata=_DISSOLVED_OXYGEN_SATURATION_METADATA,
    source_name="dissolved_o2_saturation",
    source_units=frozenset({"%"}),
)
CHLOROPHYLL_FLUORESCENCE = RawVariable(
    name="chlorophyll_fluorescence_raw_counts",
    cf_metadata=CFMetadata(
        units="count", long_name="Chlorophyll fluorescence (raw counts)"
    ),
    source_name="chlorophyll",
    source_units=_COUNTS,
)
OPTICAL_BACKSCATTER = RawVariable(
    name="optical_backscatter_raw_counts",
    cf_metadata=CFMetadata(
        units="count", long_name="Optical backscatter (raw counts)"
    ),
    source_name="backscatter",
    source_units=_COUNTS,
)
PHYCOERYTHRIN_FLUORESCENCE = RawVariable(
    name="phycoerythrin_fluorescence_raw_counts",
    cf_metadata=CFMetadata(
        units="count", long_name="Phycoerythrin fluorescence (raw counts)"
    ),
    source_name="phycoerythrin",
    source_units=_COUNTS,
)
CDOM_FLUORESCENCE = RawVariable(
    name="cdom_fluorescence_raw_counts",
    cf_metadata=CFMetadata(
        units="count", long_name="CDOM fluorescence (raw counts)"
    ),
    source_name="cdom",
    source_units=_COUNTS,
)

# ---------------------------------------------------------------------------
# Metadata variables: one scalar per dataset, in `Dataset.metadata`.
# ---------------------------------------------------------------------------

LATITUDE = MetadataVariable(
    name="latitude",
    cf_metadata=CFMetadata(
        units="degrees_north", long_name="Latitude", standard_name="latitude"
    ),
)
LONGITUDE = MetadataVariable(
    name="longitude",
    cf_metadata=CFMetadata(
        units="degrees_east", long_name="Longitude", standard_name="longitude"
    ),
)
ATMOSPHERIC_PRESSURE_REFERENCE = MetadataVariable(
    name="atmospheric_pressure",
    cf_metadata=CFMetadata(
        units="dbar",
        long_name="Atmospheric pressure subtracted to give sea pressure",
        standard_name="air_pressure",
    ),
)

# ---------------------------------------------------------------------------
# Derived variables: computed from the variables above.
#
# Each `compute` is called with its dependencies' values positionally, in
# `dependencies` order. gsw functions are referenced directly wherever
# their argument order already matches.
# ---------------------------------------------------------------------------


def _subtract(minuend: npt.NDArray[Any], subtrahend: Any) -> npt.NDArray[Any]:
    """Subtract `subtrahend` from `minuend`.

    Parameters
    ----------
    minuend : numpy.typing.NDArray
        The array to subtract from.
    subtrahend : array_like
        The value or array to subtract.

    Returns
    -------
    numpy.typing.NDArray
        ``minuend - subtrahend``.
    """
    return minuend - subtrahend


def _freezing_point(
    absolute_salinity: npt.NDArray[Any], sea_pressure: npt.NDArray[Any]
) -> npt.NDArray[Any]:
    """Conservative Temperature at which air-free seawater freezes.

    Parameters
    ----------
    absolute_salinity : numpy.typing.NDArray
        Absolute salinity, in g/kg.
    sea_pressure : numpy.typing.NDArray
        Sea pressure, in dbar.

    Returns
    -------
    numpy.typing.NDArray
        `gsw.CT_freezing` with ``saturation_fraction=0``: dissolved-air
        effects on the freezing point are not modeled.
    """
    return gsw.CT_freezing(absolute_salinity, sea_pressure, 0)


def _litres_per_kilogram(density_anomaly: npt.NDArray[Any]) -> Any:
    """Kilograms of sea water per litre at the sea surface.

    Parameters
    ----------
    density_anomaly : numpy.typing.NDArray
        Potential density anomaly referenced to 0 dbar (``gsw.sigma0``),
        in kg/m3.

    Returns
    -------
    numpy.typing.NDArray
        ``(density_anomaly + 1000) / 1000``, in kg/L.
    """
    return (density_anomaly + 1000.0) / 1000.0


def _oxygen_concentration_from_saturation(
    saturation: npt.NDArray[Any],
    solubility: npt.NDArray[Any],
    density_anomaly: npt.NDArray[Any],
) -> npt.NDArray[Any]:
    """Dissolved oxygen concentration from a measured saturation.

    Parameters
    ----------
    saturation : numpy.typing.NDArray
        Measured dissolved oxygen saturation, in percent.
    solubility : numpy.typing.NDArray
        Oxygen solubility at 100% air-sea equilibrium (`gsw.O2sol`, Garcia
        & Gordon 1992 fit to Benson & Krause 1984), in umol/kg.
    density_anomaly : numpy.typing.NDArray
        Potential density anomaly (``gsw.sigma0``), in kg/m3.

    Returns
    -------
    numpy.typing.NDArray
        ``saturation / 100 * solubility * (density_anomaly + 1000) / 1000``,
        in umol/L.
    """
    return (
        saturation / 100.0 * solubility * _litres_per_kilogram(density_anomaly)
    )


def _oxygen_saturation_from_concentration(
    concentration: npt.NDArray[Any],
    solubility: npt.NDArray[Any],
    density_anomaly: npt.NDArray[Any],
) -> npt.NDArray[Any]:
    """Dissolved oxygen saturation from a measured concentration.

    The inverse of `_oxygen_concentration_from_saturation`.

    Parameters
    ----------
    concentration : numpy.typing.NDArray
        Measured dissolved oxygen concentration, in umol/L.
    solubility : numpy.typing.NDArray
        Oxygen solubility at 100% air-sea equilibrium (`gsw.O2sol`), in
        umol/kg.
    density_anomaly : numpy.typing.NDArray
        Potential density anomaly (``gsw.sigma0``), in kg/m3.

    Returns
    -------
    numpy.typing.NDArray
        ``100 * concentration / (solubility * (density_anomaly + 1000) /
        1000)``, in percent.
    """
    return (
        100.0
        * concentration
        / (solubility * _litres_per_kilogram(density_anomaly))
    )


def _oxygen_per_unit_mass(
    concentration: npt.NDArray[Any], density_anomaly: npt.NDArray[Any]
) -> npt.NDArray[Any]:
    """Dissolved oxygen per unit mass from a per-volume concentration.

    Parameters
    ----------
    concentration : numpy.typing.NDArray
        Dissolved oxygen concentration, in umol/L.
    density_anomaly : numpy.typing.NDArray
        Potential density anomaly (``gsw.sigma0``), in kg/m3.

    Returns
    -------
    numpy.typing.NDArray
        ``concentration * 1000 / (density_anomaly + 1000)``, in umol/kg.
    """
    return concentration / _litres_per_kilogram(density_anomaly)


SEA_PRESSURE = DerivedVariable(
    name="sea_pressure",
    cf_metadata=CFMetadata(
        units="dbar",
        long_name="Sea pressure",
        standard_name="sea_water_pressure_due_to_sea_water",
    ),
    compute=_subtract,
    dependencies=(ABSOLUTE_PRESSURE, ATMOSPHERIC_PRESSURE_REFERENCE),
)
Z = DerivedVariable(
    name="z",
    cf_metadata=CFMetadata(
        units="m", long_name="Height", standard_name="height"
    ),
    compute=gsw.z_from_p,
    dependencies=(SEA_PRESSURE, LATITUDE),
)
PRACTICAL_SALINITY = DerivedVariable(
    name="practical_salinity",
    cf_metadata=CFMetadata(
        units="1e-3",
        long_name="Practical salinity",
        standard_name="sea_water_practical_salinity",
    ),
    compute=gsw.SP_from_C,
    dependencies=(ELECTRICAL_CONDUCTIVITY, TEMPERATURE, SEA_PRESSURE),
)
ABSOLUTE_SALINITY = DerivedVariable(
    name="absolute_salinity",
    cf_metadata=CFMetadata(
        units="g kg-1",
        long_name="Absolute salinity",
        standard_name="sea_water_absolute_salinity",
    ),
    compute=gsw.SA_from_SP,
    dependencies=(PRACTICAL_SALINITY, SEA_PRESSURE, LONGITUDE, LATITUDE),
)
CONSERVATIVE_TEMPERATURE = DerivedVariable(
    name="conservative_temperature",
    cf_metadata=CFMetadata(
        units="degree_C",
        long_name="Conservative temperature",
        standard_name="sea_water_conservative_temperature",
    ),
    compute=gsw.CT_from_t,
    dependencies=(ABSOLUTE_SALINITY, TEMPERATURE, SEA_PRESSURE),
)
DENSITY_ANOMALY = DerivedVariable(
    name="density_anomaly",
    cf_metadata=CFMetadata(
        units="kg m-3",
        long_name="Potential density anomaly (sigma0)",
        standard_name="sea_water_sigma_theta",
    ),
    compute=gsw.sigma0,
    dependencies=(ABSOLUTE_SALINITY, CONSERVATIVE_TEMPERATURE),
)
POTENTIAL_TEMPERATURE = DerivedVariable(
    name="potential_temperature",
    cf_metadata=CFMetadata(
        units="degree_C",
        long_name="Potential temperature",
        standard_name="sea_water_potential_temperature",
    ),
    compute=gsw.pt0_from_t,
    dependencies=(ABSOLUTE_SALINITY, TEMPERATURE, SEA_PRESSURE),
)
SPEED_OF_SOUND = DerivedVariable(
    name="speed_of_sound",
    cf_metadata=CFMetadata(
        units="m s-1",
        long_name="Speed of sound in sea water",
        standard_name="speed_of_sound_in_sea_water",
    ),
    compute=gsw.sound_speed,
    dependencies=(ABSOLUTE_SALINITY, CONSERVATIVE_TEMPERATURE, SEA_PRESSURE),
)
SEA_WATER_DENSITY = DerivedVariable(
    name="sea_water_density",
    cf_metadata=CFMetadata(
        units="kg m-3",
        long_name="In-situ density",
        standard_name="sea_water_density",
    ),
    compute=gsw.rho,
    dependencies=(ABSOLUTE_SALINITY, CONSERVATIVE_TEMPERATURE, SEA_PRESSURE),
)
SPICINESS = DerivedVariable(
    name="spiciness",
    cf_metadata=CFMetadata(
        units="kg m-3", long_name="Spiciness (referenced to 0 dbar)"
    ),
    compute=gsw.spiciness0,
    dependencies=(ABSOLUTE_SALINITY, CONSERVATIVE_TEMPERATURE),
)
FREEZING_POINT = DerivedVariable(
    name="freezing_point",
    cf_metadata=CFMetadata(
        units="degree_C",
        long_name="Freezing point (conservative temperature)",
    ),
    compute=_freezing_point,
    dependencies=(ABSOLUTE_SALINITY, SEA_PRESSURE),
)
THERMAL_EXPANSION_COEFFICIENT = DerivedVariable(
    name="thermal_expansion_coefficient",
    cf_metadata=CFMetadata(
        units="K-1", long_name="Thermal expansion coefficient"
    ),
    compute=gsw.alpha,
    dependencies=(ABSOLUTE_SALINITY, CONSERVATIVE_TEMPERATURE, SEA_PRESSURE),
)
HALINE_CONTRACTION_COEFFICIENT = DerivedVariable(
    name="haline_contraction_coefficient",
    cf_metadata=CFMetadata(
        units="kg g-1", long_name="Haline contraction coefficient"
    ),
    compute=gsw.beta,
    dependencies=(ABSOLUTE_SALINITY, CONSERVATIVE_TEMPERATURE, SEA_PRESSURE),
)
OXYGEN_SOLUBILITY = DerivedVariable(
    name="oxygen_solubility",
    cf_metadata=CFMetadata(
        units="umol kg-1",
        long_name="Oxygen solubility at 100% air-sea equilibrium",
    ),
    compute=gsw.O2sol,
    dependencies=(
        ABSOLUTE_SALINITY,
        CONSERVATIVE_TEMPERATURE,
        SEA_PRESSURE,
        LONGITUDE,
        LATITUDE,
    ),
)
DISSOLVED_OXYGEN_CONCENTRATION_DERIVED = DerivedVariable(
    name="dissolved_oxygen_concentration",
    cf_metadata=_DISSOLVED_OXYGEN_CONCENTRATION_METADATA,
    compute=_oxygen_concentration_from_saturation,
    dependencies=(
        DISSOLVED_OXYGEN_SATURATION_RAW,
        OXYGEN_SOLUBILITY,
        DENSITY_ANOMALY,
    ),
)
DISSOLVED_OXYGEN_SATURATION_DERIVED = DerivedVariable(
    name="dissolved_oxygen_saturation",
    cf_metadata=_DISSOLVED_OXYGEN_SATURATION_METADATA,
    compute=_oxygen_saturation_from_concentration,
    dependencies=(
        DISSOLVED_OXYGEN_CONCENTRATION_RAW,
        OXYGEN_SOLUBILITY,
        DENSITY_ANOMALY,
    ),
)

# ---------------------------------------------------------------------------
# Read-or-derive variables.
# ---------------------------------------------------------------------------

DISSOLVED_OXYGEN_CONCENTRATION = MaybeRawVariable(
    raw=DISSOLVED_OXYGEN_CONCENTRATION_RAW,
    derived=DISSOLVED_OXYGEN_CONCENTRATION_DERIVED,
)
DISSOLVED_OXYGEN_SATURATION = MaybeRawVariable(
    raw=DISSOLVED_OXYGEN_SATURATION_RAW,
    derived=DISSOLVED_OXYGEN_SATURATION_DERIVED,
)

# ---------------------------------------------------------------------------
# Derived from read-or-derive variables.
# ---------------------------------------------------------------------------

OXYGEN_PER_UNIT_MASS = DerivedVariable(
    name="oxygen_per_unit_mass",
    cf_metadata=CFMetadata(
        units="umol kg-1",
        long_name="Dissolved oxygen per unit mass",
        standard_name="moles_of_oxygen_per_unit_mass_in_sea_water",
    ),
    compute=_oxygen_per_unit_mass,
    dependencies=(DISSOLVED_OXYGEN_CONCENTRATION, DENSITY_ANOMALY),
)

# ---------------------------------------------------------------------------
# Indexes.
# ---------------------------------------------------------------------------

_ALL: tuple[Variable, ...] = (
    TEMPERATURE,
    ELECTRICAL_CONDUCTIVITY,
    ABSOLUTE_PRESSURE,
    CONDUCTIVITY_CELL_TEMPERATURE,
    PRESSURE_GAUGE_TEMPERATURE,
    BOTTOM_PRESSURE_RECORDER_PRESSURE,
    BOTTOM_PRESSURE_RECORDER_INTERNAL_TEMPERATURE,
    BAROMETER_PRESSURE,
    BAROMETER_INTERNAL_TEMPERATURE,
    DISSOLVED_OXYGEN_CONCENTRATION,
    DISSOLVED_OXYGEN_SATURATION,
    CHLOROPHYLL_FLUORESCENCE,
    OPTICAL_BACKSCATTER,
    PHYCOERYTHRIN_FLUORESCENCE,
    CDOM_FLUORESCENCE,
    LATITUDE,
    LONGITUDE,
    ATMOSPHERIC_PRESSURE_REFERENCE,
    SEA_PRESSURE,
    Z,
    PRACTICAL_SALINITY,
    ABSOLUTE_SALINITY,
    CONSERVATIVE_TEMPERATURE,
    DENSITY_ANOMALY,
    POTENTIAL_TEMPERATURE,
    SPEED_OF_SOUND,
    SEA_WATER_DENSITY,
    SPICINESS,
    FREEZING_POINT,
    THERMAL_EXPANSION_COEFFICIENT,
    HALINE_CONTRACTION_COEFFICIENT,
    OXYGEN_SOLUBILITY,
    OXYGEN_PER_UNIT_MASS,
)


def _index_by_name(variables: tuple[Variable, ...]) -> Mapping[str, Variable]:
    """Build a read-only name -> variable index, rejecting duplicate names.

    Parameters
    ----------
    variables : tuple[Variable, ...]
        Every catalogued variable.

    Returns
    -------
    Mapping[str, Variable]
        Read-only mapping from each variable's `name` to the variable.

    Raises
    ------
    ValueError
        If two variables share a name.
    """
    index: dict[str, Variable] = {}
    for variable in variables:
        if variable.name in index:
            raise ValueError(
                f"Duplicate variable name in catalog: {variable.name!r}"
            )
        index[variable.name] = variable
    return types.MappingProxyType(index)


VARIABLES: Mapping[str, Variable] = _index_by_name(_ALL)
"""Every catalogued (public) variable, keyed by its `name`.

A `MaybeRawVariable`'s components are not included: they share its name,
and only the `MaybeRawVariable` itself is ever named outside the catalog.
"""

MAYBE_RAW_VARIABLES: tuple[MaybeRawVariable, ...] = tuple(
    v for v in _ALL if isinstance(v, MaybeRawVariable)
)
"""Every read-or-derive variable."""

RAW_VARIABLES: Mapping[str, ReadableVariable] = types.MappingProxyType(
    {
        (v.source_name if isinstance(v, RawVariable) else v.raw.source_name): v
        for v in _ALL
        if isinstance(v, RawVariable | MaybeRawVariable)
    }
)
"""Every variable that can be read from a ``.rsk`` file, keyed by the
pyrsktools channel ``longName`` it is read from.

A read-or-derive variable is keyed by its raw component's `source_name`
but maps to the `MaybeRawVariable` itself, the key its channel is stored
under.
"""
