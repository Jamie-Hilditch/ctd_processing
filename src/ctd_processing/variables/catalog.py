"""Every variable the package knows about: raw, metadata and derived.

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
    MetadataVariable,
    RawVariable,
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
    "DISSOLVED_OXYGEN_SATURATION",
    "ELECTRICAL_CONDUCTIVITY",
    "FREEZING_POINT",
    "HALINE_CONTRACTION_COEFFICIENT",
    "LATITUDE",
    "LONGITUDE",
    "OPTICAL_BACKSCATTER",
    "OXYGEN_CONCENTRATION_FROM_SATURATION",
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
BAROMETER_PRESSURE = RawVariable(
    name="barometer_atmospheric_pressure",
    cf_metadata=CFMetadata(
        units="dbar",
        long_name="Barometer atmospheric pressure",
        standard_name="air_pressure",
    ),
    source_name="barometer_pressure",
    source_units=frozenset({"dbar"}),
)
BAROMETER_INTERNAL_TEMPERATURE = RawVariable(
    name="barometer_internal_temperature",
    cf_metadata=CFMetadata(
        units="degree_C", long_name="Barometer internal temperature"
    ),
    source_name="barometer_temperature",
    source_units=_DEGREES_C,
)
DISSOLVED_OXYGEN_CONCENTRATION = RawVariable(
    name="dissolved_oxygen_concentration",
    cf_metadata=CFMetadata(
        units="umol L-1",
        long_name="Dissolved oxygen concentration",
        standard_name=(
            "mole_concentration_of_dissolved_molecular_oxygen_in_sea_water"
        ),
    ),
    source_name="dissolved_o2_concentration",
    source_units=frozenset({"µmol/l", "µmol/L", "umol/l", "umol/L"}),
)
DISSOLVED_OXYGEN_SATURATION = RawVariable(
    name="dissolved_oxygen_saturation",
    cf_metadata=CFMetadata(
        units="percent",
        long_name="Dissolved oxygen saturation",
        standard_name="fractional_saturation_of_oxygen_in_sea_water",
    ),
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


def _oxygen_from_saturation(
    solubility: npt.NDArray[Any], saturation: npt.NDArray[Any]
) -> npt.NDArray[Any]:
    """Oxygen concentration from measured saturation and the solubility.

    Parameters
    ----------
    solubility : numpy.typing.NDArray
        Oxygen solubility at 100% air-sea equilibrium, in umol/kg.
    saturation : numpy.typing.NDArray
        Measured dissolved oxygen saturation, in percent.

    Returns
    -------
    numpy.typing.NDArray
        ``solubility * saturation / 100``, in umol/kg.
    """
    return solubility * (saturation / 100.0)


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
OXYGEN_CONCENTRATION_FROM_SATURATION = DerivedVariable(
    name="oxygen_concentration_from_saturation",
    cf_metadata=CFMetadata(
        units="umol kg-1",
        long_name="Dissolved oxygen concentration (derived from saturation)",
        standard_name=(
            "mole_concentration_of_dissolved_molecular_oxygen_in_sea_water"
        ),
    ),
    compute=_oxygen_from_saturation,
    dependencies=(OXYGEN_SOLUBILITY, DISSOLVED_OXYGEN_SATURATION),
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
    OXYGEN_CONCENTRATION_FROM_SATURATION,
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
"""Every catalogued variable, keyed by its `name`."""

RAW_VARIABLES: Mapping[str, RawVariable] = types.MappingProxyType(
    {v.source_name: v for v in _ALL if isinstance(v, RawVariable)}
)
"""Every raw variable, keyed by its pyrsktools `source_name`."""
