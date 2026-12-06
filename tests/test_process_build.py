"""Tests for ctd_processing.process.build."""

import dataclasses
import datetime
import logging
from pathlib import Path

import numpy as np
import pyrsktools
import pytest

from ctd_processing.config import ProjectSettings
from ctd_processing.logging_utils import VERBOSE
from ctd_processing.process.build import build_dataset
from ctd_processing.variables.catalog import (
    ABSOLUTE_PRESSURE,
    DISSOLVED_OXYGEN_SATURATION,
    ELECTRICAL_CONDUCTIVITY,
    RAW_VARIABLES,
    TEMPERATURE,
)
from ctd_processing.variables.model import DerivedVariable, RawVariable


def _read_rsk(file: Path) -> pyrsktools.RSK:
    """Open and fully read a real `.rsk` file for testing `build_dataset`.

    Test-only convenience -- `ctd_processing.process.process_deployment`
    does its own inline open/resolve-settings/read sequence instead of a
    one-shot helper, since it needs to resolve settings in between.
    """
    with pyrsktools.RSK(str(file)) as rsk:
        rsk.readdata()
    return rsk


@pytest.mark.requires_example_data
def test_build_dataset_time_channel_matches_rsk(
    example_rsk_path: Path,
) -> None:
    """The Dataset's time channel matches rsk.data['timestamp']."""
    rsk = _read_rsk(example_rsk_path)

    dataset = build_dataset(rsk, example_rsk_path, ProjectSettings())

    assert np.array_equal(dataset.time.data, rsk.data["timestamp"])
    assert dataset.length == rsk.data.size


@pytest.mark.requires_example_data
def test_build_dataset_metadata_from_instrument_and_project(
    example_rsk_path: Path,
) -> None:
    """Dataset metadata pulls instrument/deployment/project info."""
    rsk = _read_rsk(example_rsk_path)
    assert rsk.instrument is not None
    assert rsk.epoch is not None
    project = ProjectSettings(name="test-cruise")

    dataset = build_dataset(rsk, example_rsk_path, project)

    assert dataset.metadata["source_file"] == str(example_rsk_path)
    assert dataset.metadata["instrument_model"] == rsk.instrument.model
    assert (
        dataset.metadata["instrument_serial_number"] == rsk.instrument.serialID
    )
    assert (
        dataset.metadata["instrument_firmware_version"]
        == rsk.instrument.firmwareVersion
    )
    assert dataset.metadata["deployment_start_time"] == rsk.epoch.startTime
    assert dataset.metadata["deployment_end_time"] == rsk.epoch.endTime
    assert dataset.metadata["project_name"] == "test-cruise"


def _expected_source_names(rsk: pyrsktools.RSK) -> set[str]:
    """RBR longNames in `rsk.data` that are catalogued raw variables.

    Read-or-derive variables are excluded: they are read only when
    declared raw (see `sources`).
    """
    data_field_names = rsk.data.dtype.names or ()
    return {
        c.longName
        for c in rsk.channels
        if c.longName in data_field_names
        and isinstance(RAW_VARIABLES.get(c.longName), RawVariable)
    }


def _source_names(dataset) -> set[str]:
    """Every channel's `source_channel_name` metadata entry."""
    return {
        channel.metadata["source_channel_name"]
        for channel in dataset.channels.values()
    }


@pytest.mark.requires_example_data
def test_build_dataset_keys_channels_by_catalog_variable(
    example_rsk_path: Path,
) -> None:
    """Channels are keyed by their catalog RawVariable.

    The pyrsktools longName survives only as `source_channel_name`, the
    channel's sole metadata entry -- CF metadata lives on the variable.
    """
    rsk = _read_rsk(example_rsk_path)

    dataset = build_dataset(rsk, example_rsk_path, ProjectSettings())

    temperature = dataset.channels[TEMPERATURE]
    assert temperature.metadata == {"source_channel_name": "temperature"}
    assert np.array_equal(temperature.data, rsk.data["temperature"])

    pressure = dataset.channels[ABSOLUTE_PRESSURE]
    assert pressure.metadata == {"source_channel_name": "pressure"}
    assert np.array_equal(pressure.data, rsk.data["pressure"])

    assert dataset.channels[ELECTRICAL_CONDUCTIVITY].metadata == {
        "source_channel_name": "conductivity"
    }


@pytest.mark.requires_example_data
def test_build_dataset_covers_every_catalogued_data_channel(
    example_rsk_path: Path,
) -> None:
    """Every catalogued rsk.channels entry with a data column is read."""
    rsk = _read_rsk(example_rsk_path)

    dataset = build_dataset(rsk, example_rsk_path, ProjectSettings())

    assert _source_names(dataset) == _expected_source_names(rsk)
    assert all(
        variable is RAW_VARIABLES[channel.metadata["source_channel_name"]]
        for variable, channel in dataset.channels.items()
    )


@pytest.mark.requires_example_data
def test_build_dataset_skips_uncatalogued_channels_with_info_log(
    example_rsk_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """RBR-derived sea_pressure/salinity/depth are not read, with an INFO log.

    They are derived variables here, computed by the pipeline itself.
    """
    rsk = _read_rsk(example_rsk_path)
    data_field_names = rsk.data.dtype.names or ()
    present = {"sea_pressure", "salinity", "depth"} & set(data_field_names)
    assert present, "example file should carry RBR-derived channels"
    caplog.set_level(logging.INFO, logger="ctd_processing.process.build")

    dataset = build_dataset(rsk, example_rsk_path, ProjectSettings())

    assert not present & _source_names(dataset)
    [message] = [
        record.getMessage()
        for record in caplog.records
        if record.levelno == logging.INFO
        and "not catalogued raw variables" in record.getMessage()
    ]
    for name in present:
        assert name in message


@pytest.mark.requires_example_data
def test_build_dataset_covers_every_data_channel_for_fluorometer_instrument(
    example_rsk_path_fluorometer: Path,
) -> None:
    """build_dataset also covers a differently-configured instrument.

    No sea_pressure, has backscatter/chlorophyll/cdom, no oxygen channel.
    """
    rsk = _read_rsk(example_rsk_path_fluorometer)

    dataset = build_dataset(
        rsk, example_rsk_path_fluorometer, ProjectSettings()
    )

    assert _source_names(dataset) == _expected_source_names(rsk)


@pytest.mark.requires_example_data
def test_build_dataset_covers_every_data_channel_for_oxygen_instrument(
    example_rsk_path_oxygen: Path,
) -> None:
    """build_dataset also covers a third instrument, with real oxygen data."""
    rsk = _read_rsk(example_rsk_path_oxygen)

    dataset = build_dataset(rsk, example_rsk_path_oxygen, ProjectSettings())

    assert _source_names(dataset) == _expected_source_names(rsk)


@pytest.mark.requires_example_data
def test_build_dataset_maps_dissolved_oxygen_saturation_channel(
    example_rsk_path_oxygen: Path,
) -> None:
    """A read-or-derive channel declared raw is read under its variable.

    The raw pyrsktools identifier survives only as `source_channel_name`.
    """
    rsk = _read_rsk(example_rsk_path_oxygen)

    dataset = build_dataset(
        rsk,
        example_rsk_path_oxygen,
        ProjectSettings(),
        sources={DISSOLVED_OXYGEN_SATURATION: DISSOLVED_OXYGEN_SATURATION.raw},
    )

    oxygen = dataset.channels[DISSOLVED_OXYGEN_SATURATION]
    assert oxygen.metadata == {"source_channel_name": "dissolved_o2_saturation"}
    assert np.array_equal(oxygen.data, rsk.data["dissolved_o2_saturation"])


@pytest.mark.requires_example_data
@pytest.mark.parametrize(
    "source",
    [None, DISSOLVED_OXYGEN_SATURATION.derived],
    ids=["skipped", "derived"],
)
def test_build_dataset_skips_read_or_derive_channel_not_declared_raw(
    example_rsk_path_oxygen: Path,
    caplog: pytest.LogCaptureFixture,
    source: DerivedVariable | None,
) -> None:
    """A read-or-derive channel not declared raw is never read."""
    rsk = _read_rsk(example_rsk_path_oxygen)

    with caplog.at_level(logging.INFO, logger="ctd_processing.process.build"):
        dataset = build_dataset(
            rsk,
            example_rsk_path_oxygen,
            ProjectSettings(),
            sources={DISSOLVED_OXYGEN_SATURATION: source},
        )

    assert DISSOLVED_OXYGEN_SATURATION not in dataset.channels
    assert any(
        "not declared raw" in r.getMessage()
        and "dissolved_o2_saturation" in r.getMessage()
        for r in caplog.records
    )


@pytest.mark.requires_example_data
def test_build_dataset_rejects_unit_mismatch(example_rsk_path: Path) -> None:
    """A channel recorded in units the catalog does not expect is an error."""
    rsk = _read_rsk(example_rsk_path)
    rsk.channels = [
        dataclasses.replace(c, units="K", unitsPlainText="K")
        if c.longName == "temperature"
        else c
        for c in rsk.channels
    ]

    with pytest.raises(ValueError, match="units"):
        build_dataset(rsk, example_rsk_path, ProjectSettings())


@pytest.mark.requires_example_data
def test_build_dataset_logs_at_verbose_level(
    example_rsk_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """build_dataset logs the read and each add_channel at VERBOSE."""
    rsk = _read_rsk(example_rsk_path)
    caplog.set_level(VERBOSE, logger="ctd_processing.process.build")

    build_dataset(rsk, example_rsk_path, ProjectSettings())

    verbose_messages = {
        record.getMessage()
        for record in caplog.records
        if record.levelno == VERBOSE
    }
    assert f"read from {example_rsk_path}" in verbose_messages
    assert "added channel 'temperature'" in verbose_messages


@pytest.mark.requires_example_data
def test_build_dataset_read_channels_restricts_extraction(
    example_rsk_path: Path,
) -> None:
    """read_channels restricts extraction to the requested raw variables."""
    rsk = _read_rsk(example_rsk_path)

    dataset = build_dataset(
        rsk, example_rsk_path, ProjectSettings(), [ELECTRICAL_CONDUCTIVITY]
    )

    assert set(dataset.channels) == {ELECTRICAL_CONDUCTIVITY}
    assert dataset.channels[ELECTRICAL_CONDUCTIVITY].metadata == {
        "source_channel_name": "conductivity"
    }


@pytest.mark.requires_example_data
def test_build_dataset_read_channels_empty_extracts_everything(
    example_rsk_path: Path,
) -> None:
    """The default and an explicit empty read_channels both mean "all"."""
    rsk = _read_rsk(example_rsk_path)

    unfiltered = build_dataset(rsk, example_rsk_path, ProjectSettings())
    explicit_empty = build_dataset(rsk, example_rsk_path, ProjectSettings(), [])

    assert set(unfiltered.channels) == set(explicit_empty.channels)
    assert len(unfiltered.channels) > 1


@pytest.mark.requires_example_data
def test_build_dataset_read_channels_missing_variable_raises(
    example_rsk_path_fluorometer: Path,
) -> None:
    """A requested raw variable absent from the file is an error."""
    rsk = _read_rsk(example_rsk_path_fluorometer)
    data_field_names = rsk.data.dtype.names or ()
    assert "dissolved_o2_saturation" not in data_field_names

    with pytest.raises(
        ValueError, match="dissolved_oxygen_saturation"
    ) as excinfo:
        build_dataset(
            rsk,
            example_rsk_path_fluorometer,
            ProjectSettings(),
            [TEMPERATURE, DISSOLVED_OXYGEN_SATURATION],
        )
    assert "read_channels" in str(excinfo.value)


@pytest.mark.requires_example_data
def test_build_dataset_records_read_start_end_time_when_given(
    example_rsk_path: Path,
) -> None:
    """start_time/end_time, if passed, are recorded into metadata."""
    rsk = _read_rsk(example_rsk_path)
    start = datetime.datetime(2026, 1, 1)
    end = datetime.datetime(2026, 1, 2)

    dataset = build_dataset(
        rsk, example_rsk_path, ProjectSettings(), (), start, end
    )

    assert dataset.metadata["read_start_time"] == start
    assert dataset.metadata["read_end_time"] == end


@pytest.mark.requires_example_data
def test_build_dataset_read_start_end_time_default_to_none(
    example_rsk_path: Path,
) -> None:
    """Without start_time/end_time, the metadata records None for both."""
    rsk = _read_rsk(example_rsk_path)

    dataset = build_dataset(rsk, example_rsk_path, ProjectSettings())

    assert dataset.metadata["read_start_time"] is None
    assert dataset.metadata["read_end_time"] is None
