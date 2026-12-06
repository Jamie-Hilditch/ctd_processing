"""Tests for ctd_processing.variables.catalog."""

from pathlib import Path

import pyrsktools
import pytest

from ctd_processing.variables import catalog
from ctd_processing.variables.model import (
    DerivedVariable,
    MaybeRawVariable,
    MetadataVariable,
    RawVariable,
    raw_source,
)

_EXAMPLE_DATA = Path(__file__).parent / "example_data"

# pyrsktools channels found in the example files that are derived by
# Ruskin/pyrsktools, so deliberately have no raw variable.
_KNOWN_DERIVED_SOURCES = {"depth", "salinity", "sea_pressure"}


def test_names_are_unique_and_indexed() -> None:
    """VARIABLES indexes every variable by a unique name."""
    for name, variable in catalog.VARIABLES.items():
        assert variable.name == name


def test_every_variable_has_units_and_long_name() -> None:
    """CF metadata is complete enough for every output variable."""
    for variable in catalog.VARIABLES.values():
        assert variable.cf_metadata.units
        assert variable.cf_metadata.long_name


def test_every_dependency_is_catalogued() -> None:
    """The graph is closed: no derived variable depends on a stray object.

    A read-or-derive variable's derived component may depend on another
    one's raw component, so the components count as catalogued too.
    """
    public = set(catalog.VARIABLES.values())
    components = {
        component
        for maybe in catalog.MAYBE_RAW_VARIABLES
        for component in (maybe.raw, maybe.derived)
    }
    catalogued = public | components
    for variable in catalogued:
        for dependency in variable.dependencies:
            assert dependency in catalogued, (variable, dependency)


def test_read_or_derive_components_are_not_indexed_by_name() -> None:
    """Only the MaybeRawVariable is named; its components share its name."""
    assert catalog.MAYBE_RAW_VARIABLES == (
        catalog.DISSOLVED_OXYGEN_CONCENTRATION,
        catalog.DISSOLVED_OXYGEN_SATURATION,
    )
    for maybe in catalog.MAYBE_RAW_VARIABLES:
        assert catalog.VARIABLES[maybe.name] is maybe
        assert maybe.raw.name == maybe.derived.name == maybe.name


def test_read_or_derive_components_derive_from_raw_components() -> None:
    """A derived component depends on the other's raw component only."""
    concentration = catalog.DISSOLVED_OXYGEN_CONCENTRATION
    saturation = catalog.DISSOLVED_OXYGEN_SATURATION
    assert saturation.raw in concentration.derived.dependencies
    assert concentration.raw in saturation.derived.dependencies
    for maybe in catalog.MAYBE_RAW_VARIABLES:
        assert not any(
            isinstance(dependency, MaybeRawVariable)
            for dependency in maybe.derived.dependencies
        )


def test_raw_variables_index_by_source_name() -> None:
    """RAW_VARIABLES maps each pyrsktools longName to its readable variable.

    A read-or-derive variable maps to the MaybeRawVariable itself.
    """
    readable = [
        v
        for v in catalog.VARIABLES.values()
        if isinstance(v, RawVariable | MaybeRawVariable)
    ]
    assert len(catalog.RAW_VARIABLES) == len(readable)
    for source_name, variable in catalog.RAW_VARIABLES.items():
        assert raw_source(variable).source_name == source_name
    assert (
        catalog.RAW_VARIABLES["dissolved_o2_saturation"]
        is catalog.DISSOLVED_OXYGEN_SATURATION
    )


def test_derived_variables_are_never_raw() -> None:
    """Quantities Ruskin derives are not declared as raw variables."""
    for source_name in _KNOWN_DERIVED_SOURCES:
        assert source_name not in catalog.RAW_VARIABLES


@pytest.mark.parametrize(
    "path", sorted(_EXAMPLE_DATA.glob("*.rsk")), ids=lambda p: p.name
)
def test_example_channels_are_catalogued_with_matching_units(
    path: Path,
) -> None:
    """Every measured example channel has a raw variable accepting its units."""
    with pyrsktools.RSK(str(path)) as rsk:
        for channel in rsk.channels:
            if channel.longName in _KNOWN_DERIVED_SOURCES:
                continue
            variable = catalog.RAW_VARIABLES.get(channel.longName)
            assert variable is not None, channel.longName
            assert {channel.units, channel.unitsPlainText} & set(
                raw_source(variable).source_units
            ), (channel.longName, channel.units, channel.unitsPlainText)


def test_kinds_are_as_declared() -> None:
    """Spot-check the three kinds."""
    assert isinstance(catalog.TEMPERATURE, RawVariable)
    assert isinstance(catalog.LATITUDE, MetadataVariable)
    assert isinstance(catalog.SEA_PRESSURE, DerivedVariable)
    assert catalog.SEA_PRESSURE.dependencies == (
        catalog.ABSOLUTE_PRESSURE,
        catalog.ATMOSPHERIC_PRESSURE_REFERENCE,
    )


@pytest.mark.parametrize(
    ("source_name", "name", "long_name", "standard_name"),
    [
        (
            "temperature",
            "temperature",
            "Sea water temperature",
            "sea_water_temperature",
        ),
        (
            "pressure",
            "absolute_pressure",
            "Absolute pressure",
            "sea_water_pressure",
        ),
        (
            "conductivity",
            "electrical_conductivity",
            "Sea water electrical conductivity",
            "sea_water_electrical_conductivity",
        ),
        (
            "dissolved_o2_concentration",
            "dissolved_oxygen_concentration",
            "Dissolved oxygen concentration",
            "mole_concentration_of_dissolved_molecular_oxygen_in_sea_water",
        ),
        (
            "dissolved_o2_saturation",
            "dissolved_oxygen_saturation",
            "Dissolved oxygen saturation",
            "fractional_saturation_of_oxygen_in_sea_water",
        ),
        (
            "chlorophyll",
            "chlorophyll_fluorescence_raw_counts",
            "Chlorophyll fluorescence (raw counts)",
            None,
        ),
        # The BPR|zero reference barometer reads the air inside the housing,
        # not the atmosphere: no air_pressure standard_name.
        (
            "barometer_pressure",
            "barometer_pressure",
            "Reference barometer pressure inside the instrument housing",
            None,
        ),
    ],
)
def test_raw_variable_names_and_cf_metadata(
    source_name: str, name: str, long_name: str, standard_name: str | None
) -> None:
    """Raw variables rename pyrsktools channels and carry CF metadata.

    A "sea water" qualifier is dropped from the name but kept in the
    standard_name; a channel with no CF standard name (raw counts) has
    ``standard_name=None``.
    """
    variable = catalog.RAW_VARIABLES[source_name]
    assert variable.name == name
    assert variable.cf_metadata.long_name == long_name
    assert variable.cf_metadata.standard_name == standard_name


@pytest.mark.parametrize(
    ("variable", "standard_name"),
    [
        (catalog.SEA_PRESSURE, "sea_water_pressure_due_to_sea_water"),
        (catalog.PRACTICAL_SALINITY, "sea_water_practical_salinity"),
        (catalog.SPEED_OF_SOUND, "speed_of_sound_in_sea_water"),
        (
            catalog.OXYGEN_PER_UNIT_MASS,
            "moles_of_oxygen_per_unit_mass_in_sea_water",
        ),
    ],
    ids=lambda v: getattr(v, "name", v),
)
def test_derived_variable_standard_names(
    variable: DerivedVariable, standard_name: str
) -> None:
    """Derived variables carry their CF standard_name."""
    assert variable.cf_metadata.standard_name == standard_name


def test_docs_catalog_table_lists_every_variable() -> None:
    """docs/concepts/variables.md has a table row for every variable."""
    docs = Path(__file__).parents[1] / "docs" / "concepts" / "variables.md"
    text = docs.read_text(encoding="utf-8")
    missing = [
        name for name in catalog.VARIABLES if f"| `{name}` |" not in text
    ]
    assert not missing, f"Add these to {docs.name}: {missing}"
