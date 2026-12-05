"""Tests for ctd_processing.variables.catalog."""

from pathlib import Path

import pyrsktools
import pytest

from ctd_processing.variables import catalog
from ctd_processing.variables.model import (
    DerivedVariable,
    MetadataVariable,
    RawVariable,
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
    """The graph is closed: no derived variable depends on a stray object."""
    catalogued = set(catalog.VARIABLES.values())
    for variable in catalogued:
        for dependency in variable.dependencies:
            assert dependency in catalogued, (variable, dependency)


def test_raw_variables_index_by_source_name() -> None:
    """RAW_VARIABLES maps each pyrsktools longName to its raw variable."""
    raw = [v for v in catalog.VARIABLES.values() if isinstance(v, RawVariable)]
    assert len(catalog.RAW_VARIABLES) == len(raw)
    for source_name, variable in catalog.RAW_VARIABLES.items():
        assert variable.source_name == source_name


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
                variable.source_units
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
