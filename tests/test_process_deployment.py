"""Tests for ctd_processing.process."""

import datetime
import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Literal

import numpy as np
import pyarrow.parquet as pq
import pytest
import xarray as xr

import ctd_processing.process as process_module
from ctd_processing.config import (
    ChannelSettings,
    DeploymentSettings,
    DerivedVariablesSettings,
    DespikeChannelOverride,
    GeolocationSettings,
    InstrumentSettings,
    PathsSettings,
    ProcessSettings,
    RawChannelSettings,
    Settings,
    resolve_variable_settings,
)
from ctd_processing.logging_utils import VERBOSE
from ctd_processing.process import process_deployment
from ctd_processing.process.channel import Channel
from ctd_processing.process.dataset import Dataset
from ctd_processing.process.profiles import Profile
from ctd_processing.process.save import load_profile
from ctd_processing.variables.catalog import (
    ABSOLUTE_PRESSURE,
    DISSOLVED_OXYGEN_CONCENTRATION,
    DISSOLVED_OXYGEN_SATURATION,
    OXYGEN_PER_UNIT_MASS,
    SEA_PRESSURE,
)

_GEOLOCATION = GeolocationSettings(
    reference_latitude=0.0, reference_longitude=0.0
)


def _settings(
    tmp_path: Path,
    instruments: dict[str, InstrumentSettings] | None = None,
    deployments: dict[str, DeploymentSettings] | None = None,
) -> Settings:
    """Build a minimal Settings for process_deployment tests."""
    return Settings(
        paths=PathsSettings(
            rsk_directory=tmp_path / "rsk",
            profiles_directory=tmp_path / "profiles",
            binned_directory=tmp_path / "binned",
        ),
        process=ProcessSettings(geolocation=_GEOLOCATION),
        instruments=instruments or {},
        deployments=deployments or {},
    )


@pytest.mark.requires_example_data
def test_process_deployment_reads_and_returns_none(
    tmp_path: Path, example_rsk_path: Path
) -> None:
    """process_deployment reads and processes the deployment, returning None."""
    result = process_deployment(
        example_rsk_path, tmp_path / "profiles", _settings(tmp_path)
    )

    assert result is None


@pytest.mark.requires_example_data
@pytest.mark.parametrize(
    ("profile_format", "extension"),
    [("parquet", ".parquet"), ("netcdf", ".nc")],
)
def test_process_deployment_writes_one_file_per_profile(
    tmp_path: Path,
    example_rsk_path: Path,
    caplog: pytest.LogCaptureFixture,
    profile_format: Literal["netcdf", "parquet"],
    extension: str,
) -> None:
    """Every profile identified is written to profiles_directory, in format."""
    caplog.set_level(logging.INFO, logger="ctd_processing.process")
    profiles_directory = tmp_path / "profiles"
    settings = _settings(tmp_path)
    settings.process.profile_format = profile_format

    process_deployment(example_rsk_path, profiles_directory, settings)

    messages = [record.getMessage() for record in caplog.records]
    identified = next(
        int(m.split()[1])
        for m in messages
        if "Identified" in m and "profile(s)" in m
    )
    written_files = list(profiles_directory.rglob(f"*{extension}"))
    assert identified > 0
    assert len(written_files) == identified
    deployment_directory = profiles_directory / example_rsk_path.stem
    assert all(f.parent == deployment_directory for f in written_files)

    if profile_format == "parquet":
        metadata = json.loads(
            pq.read_schema(written_files[0]).metadata[
                b"ctd_processing.dataset_metadata"
            ]
        )
    else:
        with xr.open_dataset(written_files[0], engine="h5netcdf") as ds:
            metadata = dict(ds.attrs)
    assert metadata["latitude"] == 0.0
    assert metadata["longitude"] == 0.0
    assert metadata["position_source"] == "reference position"


@pytest.mark.requires_example_data
def test_process_deployment_applies_raw_channel_processing(
    tmp_path: Path,
    example_rsk_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """process_deployment's dataset has had remove_holds applied to it.

    The example file's temperature channel has known zero-order holds
    (verified in earlier work), so a VERBOSE record from `remove_holds`
    appearing here proves the full open -> readdata -> build_dataset ->
    process_raw_channels chain actually ran.
    """
    caplog.set_level(VERBOSE, logger="ctd_processing.process.raw_channels")

    process_deployment(
        example_rsk_path, tmp_path / "profiles", _settings(tmp_path)
    )

    messages = [record.getMessage() for record in caplog.records]
    assert any("zero-order hold value(s)" in m for m in messages)


@pytest.mark.requires_example_data
def test_process_deployment_recomputes_sea_pressure(
    tmp_path: Path, example_rsk_path: Path
) -> None:
    """sea_pressure is absolute_pressure minus the atmospheric pressure.

    The example file also logs its own sea_pressure channel, but that is
    never read (it is not a catalogued raw variable): sea_pressure is
    always recomputed from absolute_pressure and
    `ProcessSettings.atmospheric_pressure` (default ``10.1325`` dbar),
    and the value used is recorded in the output's metadata.
    """
    profiles_directory = tmp_path / "profiles"

    process_deployment(
        example_rsk_path, profiles_directory, _settings(tmp_path)
    )

    written_files = sorted(profiles_directory.rglob("*.parquet"))
    assert written_files
    profile_dataset = load_profile(written_files[0])
    assert profile_dataset.metadata["atmospheric_pressure"] == 10.1325
    np.testing.assert_allclose(
        profile_dataset.channels[SEA_PRESSURE].data,
        profile_dataset.channels[ABSOLUTE_PRESSURE].data - 10.1325,
        rtol=0,
        atol=1e-3,
    )


@pytest.mark.requires_example_data
def test_process_deployment_identifies_profiles(
    tmp_path: Path,
    example_rsk_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """process_deployment logs the number of profiles it identified."""
    caplog.set_level(logging.INFO, logger="ctd_processing.process")

    process_deployment(
        example_rsk_path, tmp_path / "profiles", _settings(tmp_path)
    )

    messages = [record.getMessage() for record in caplog.records]
    assert any("Identified" in m and "profile(s)" in m for m in messages)


def _count_identified_and_written(
    caplog: pytest.LogCaptureFixture, profiles_directory: Path
) -> tuple[int, int]:
    """Parse the logged "Identified N profile(s)" count; count written files."""
    messages = [record.getMessage() for record in caplog.records]
    identified = next(
        int(m.split()[1])
        for m in messages
        if "Identified" in m and "profile(s)" in m
    )
    written = len(list(profiles_directory.rglob("*.parquet")))
    return identified, written


@pytest.mark.requires_example_data
def test_process_deployment_handles_fluorometer_instrument(
    tmp_path: Path,
    example_rsk_path_fluorometer: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """process_deployment handles a second instrument with no sea_pressure.

    This instrument has no onboard sea_pressure channel; sea_pressure is
    derived from absolute_pressure and the default atmospheric pressure.
    How many profiles (if any) this deployment actually contains is not
    assumed ahead of time.
    """
    caplog.set_level(logging.INFO, logger="ctd_processing.process")
    profiles_directory = tmp_path / "profiles"
    settings = _settings(tmp_path)

    process_deployment(
        example_rsk_path_fluorometer, profiles_directory, settings
    )

    identified, written = _count_identified_and_written(
        caplog, profiles_directory
    )
    assert written == identified


@pytest.mark.requires_example_data
def test_process_deployment_handles_oxygen_instrument(
    tmp_path: Path,
    example_rsk_path_oxygen: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """process_deployment handles a third instrument, carrying real oxygen data.

    This instrument also has no onboard sea_pressure channel, so this
    proves sea_pressure is derived without any configuration. How many
    profiles (if any) this deployment actually contains is not assumed
    ahead of time.
    """
    caplog.set_level(logging.INFO, logger="ctd_processing.process")
    profiles_directory = tmp_path / "profiles"
    settings = _settings(tmp_path)

    process_deployment(example_rsk_path_oxygen, profiles_directory, settings)

    identified, written = _count_identified_and_written(
        caplog, profiles_directory
    )
    assert written == identified


@pytest.mark.requires_example_data
def test_process_deployment_skips_oxygen_unless_declared(
    tmp_path: Path,
    example_rsk_path_oxygen: Path,
) -> None:
    """By default the read-or-derive oxygen saturation is not read."""
    profiles_directory = tmp_path / "profiles"
    settings = _settings(tmp_path)

    process_deployment(example_rsk_path_oxygen, profiles_directory, settings)

    written_files = sorted(profiles_directory.rglob("*.parquet"))
    assert written_files
    profile_dataset = load_profile(written_files[0])
    assert DISSOLVED_OXYGEN_SATURATION not in profile_dataset.channels


@pytest.mark.requires_example_data
def test_process_deployment_derives_oxygen_concentration_from_saturation(
    tmp_path: Path,
    example_rsk_path_oxygen: Path,
) -> None:
    """Saturation declared raw; concentration and per-mass O2 derived.

    Reads a written profile back and confirms the real
    dissolved_oxygen_saturation channel was read, and used to derive
    dissolved_oxygen_concentration (umol/L) and oxygen_per_unit_mass
    (umol/kg), each written with its catalog CF metadata.
    """
    profiles_directory = tmp_path / "profiles"
    settings = _settings(tmp_path)
    settings.process.profile_format = "netcdf"
    settings.process.raw_channels = {
        "dissolved_oxygen_saturation": RawChannelSettings()
    }
    settings.process.derived_variables = DerivedVariablesSettings(
        dissolved_oxygen_concentration=True, oxygen_per_unit_mass=True
    )

    process_deployment(example_rsk_path_oxygen, profiles_directory, settings)

    written_files = sorted(profiles_directory.rglob("*.nc"))
    assert written_files
    profile_dataset = load_profile(written_files[0])
    channels = profile_dataset.channels
    for variable in (
        DISSOLVED_OXYGEN_SATURATION,
        DISSOLVED_OXYGEN_CONCENTRATION,
        OXYGEN_PER_UNIT_MASS,
    ):
        assert np.isfinite(channels[variable].data).any(), variable.name

    with xr.open_dataset(written_files[0], engine="h5netcdf") as ds:
        concentration = ds["dissolved_oxygen_concentration"].attrs
        per_mass = ds["oxygen_per_unit_mass"].attrs
    assert concentration["units"] == "umol L-1"
    assert concentration["standard_name"] == (
        "mole_concentration_of_dissolved_molecular_oxygen_in_sea_water"
    )
    assert per_mass["units"] == "umol kg-1"
    assert per_mass["standard_name"] == (
        "moles_of_oxygen_per_unit_mass_in_sea_water"
    )


@pytest.mark.requires_example_data
def test_process_deployment_start_end_time_restricts_real_data(
    tmp_path: Path, example_rsk_path: Path
) -> None:
    """A deployment start_time/end_time override restricts what's read.

    Runs process_deployment once unrestricted to learn the deployment's
    real time span from its (unaffected-by-restriction) `deployment_start_time`/
    `deployment_end_time` metadata, then again with a start_time/end_time
    deployment override narrowing that span to its middle half, and
    confirms the restricted run's profile data actually stays within it --
    the one place this exercises `pyrsktools.RSK.readdata(t1, t2)` against
    a real file end-to-end.
    """
    unrestricted_dir = tmp_path / "unrestricted"
    process_deployment(example_rsk_path, unrestricted_dir, _settings(tmp_path))
    unrestricted_files = sorted(unrestricted_dir.rglob("*.parquet"))
    assert unrestricted_files
    full = load_profile(unrestricted_files[0])
    full_start = np.datetime64(full.metadata["deployment_start_time"])
    full_end = np.datetime64(full.metadata["deployment_end_time"])
    span = full_end - full_start
    start = (full_start + span // 4).astype("datetime64[ms]").item()
    end = (full_end - span // 4).astype("datetime64[ms]").item()
    assert start < end

    restricted_dir = tmp_path / "restricted"
    settings = _settings(
        tmp_path,
        deployments={
            example_rsk_path.stem: DeploymentSettings(
                process={"start_time": start, "end_time": end}
            )
        },
    )

    process_deployment(example_rsk_path, restricted_dir, settings)

    restricted_files = sorted(restricted_dir.rglob("*.parquet"))
    assert restricted_files
    for path in restricted_files:
        restricted = load_profile(path)
        assert restricted.metadata["read_start_time"] is not None
        assert restricted.metadata["read_end_time"] is not None
        assert restricted.time.data.min() >= np.datetime64(start)
        assert restricted.time.data.max() <= np.datetime64(end)
    assert len(restricted_files) <= len(unrestricted_files)


class _FakeRSK:
    """A minimal stand-in for `pyrsktools.RSK`.

    Supports the context-manager protocol and the two members
    `process_deployment` actually touches directly (`instrument.serialID`
    and `readdata`), so tests don't need a real ``.rsk`` file.
    """

    def __init__(
        self, filename: str, serial_number: str, readdata_calls: list[tuple]
    ) -> None:
        self.instrument = SimpleNamespace(serialID=serial_number)
        self._readdata_calls = readdata_calls

    def __enter__(self) -> "_FakeRSK":
        return self

    def __exit__(self, *exc_info: object) -> None:
        return None

    def readdata(self, t1: object = None, t2: object = None) -> None:
        self._readdata_calls.append((t1, t2))


def _fake_save_profile(
    dataset: object,
    profile_dataset: object,
    index: int,
    directory: Path,
    process_settings: ProcessSettings,
    variable_settings: object,
) -> Path:
    """Stand in for `save_profile`, returning a path without writing."""
    return directory / f"profile_{index}.{process_settings.profile_format}"


def _profile_compute_variables_spy(
    calls: list[list[Dataset]],
):
    """Build a `compute_variables` fake recording only per-profile calls.

    The deployment-wide sea_pressure call is passed through untouched;
    every other call appends its datasets to `calls`.
    """

    def fake_compute_variables(datasets, outputs, despike=None, sources=None):
        if list(outputs) != [SEA_PRESSURE]:
            calls.append(datasets)
        return datasets

    return fake_compute_variables


def _stub_pipeline(monkeypatch: pytest.MonkeyPatch, serial_number: str) -> dict:
    """Stub pyrsktools.RSK/build_dataset/... so no real .rsk file is needed.

    Returns a dict that `captured["process_settings"]` is filled with once
    `process_deployment` resolves its variable settings (the real
    `resolve_variable_settings` still runs), `captured["variable_settings"]`
    with what the (stubbed) `process_raw_channels` received,
    `captured["atmospheric_pressure"]` with the dataset's
    ``atmospheric_pressure`` metadata when `compute_variables` is first
    called (for sea_pressure), and `captured["readdata_calls"]` with every
    `(t1, t2)` pair the fake RSK's `readdata` was called with, so tests
    can inspect exactly which resolved settings reached each step.
    `find_profiles` returns an empty list by default, so the profile loop
    itself never executes -- tests that need it to should override
    `find_profiles`/`build_dataset` after calling this.
    """
    captured: dict = {"readdata_calls": []}

    monkeypatch.setattr(
        process_module.pyrsktools,
        "RSK",
        lambda filename: _FakeRSK(
            filename, serial_number, captured["readdata_calls"]
        ),
    )

    def fake_build_dataset(
        rsk,
        file,
        project,
        read_channels=None,
        start_time=None,
        end_time=None,
        sources=None,
    ):
        return SimpleNamespace(
            metadata={"instrument_serial_number": serial_number}
        )

    monkeypatch.setattr(process_module, "build_dataset", fake_build_dataset)

    def spy_resolve_variable_settings(process_settings):
        captured["process_settings"] = process_settings
        return resolve_variable_settings(process_settings)

    monkeypatch.setattr(
        process_module,
        "resolve_variable_settings",
        spy_resolve_variable_settings,
    )

    def fake_process_raw_channels(dataset, variable_settings):
        captured["variable_settings"] = variable_settings
        return dataset

    monkeypatch.setattr(
        process_module, "process_raw_channels", fake_process_raw_channels
    )

    def fake_compute_variables(datasets, outputs, despike=None, sources=None):
        if list(outputs) == [SEA_PRESSURE]:
            captured["atmospheric_pressure"] = datasets[0].metadata[
                "atmospheric_pressure"
            ]
        return datasets

    monkeypatch.setattr(
        process_module, "compute_variables", fake_compute_variables
    )
    monkeypatch.setattr(
        process_module, "find_profiles", lambda dataset, settings: []
    )
    monkeypatch.setattr(
        process_module,
        "process_ct_lag",
        lambda dataset, spans, settings: dataset,
    )
    monkeypatch.setattr(
        process_module,
        "attach_geolocation_to_profiles",
        lambda profiles, geolocation, external_dataset: profiles,
    )
    monkeypatch.setattr(process_module, "save_profile", _fake_save_profile)

    return captured


def _real_deployment_dataset(n: int = 10) -> Dataset:
    """Build a real, subset-able Dataset for the loop tests below."""
    time = Channel(
        data=(
            np.datetime64("2026-08-09T03:04:12", "ms")
            + np.arange(n) * np.timedelta64(1, "s")
        )
    )
    dataset = Dataset(time=time)
    dataset.metadata.update(
        {
            "source_file": "/data/rsk/243188_20260809_0304.rsk",
            "instrument_serial_number": "208532",
        }
    )
    return dataset


def _two_profiles(n: int) -> list[Profile]:
    """Two disjoint profiles spanning the first and second halves of `n`."""
    half = n // 2
    return [
        Profile(down_start=0, down_end=half, up_start=half, up_end=half),
        Profile(down_start=half, down_end=n, up_start=n, up_end=n),
    ]


def test_process_deployment_applies_instrument_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An [instruments.<serial>] override reaches raw-channel processing."""
    captured = _stub_pipeline(monkeypatch, serial_number="208532")
    settings = _settings(
        tmp_path,
        instruments={
            "208532": InstrumentSettings(process={"atmospheric_pressure": 10.1})
        },
    )

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        settings,
    )

    assert captured["process_settings"].atmospheric_pressure == 10.1
    assert captured["variable_settings"].atmospheric_pressure == 10.1
    assert captured["atmospheric_pressure"] == 10.1


def test_process_deployment_deployment_override_wins_over_instrument(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A matching deployment override wins over an instrument override."""
    captured = _stub_pipeline(monkeypatch, serial_number="208532")
    settings = _settings(
        tmp_path,
        instruments={
            "208532": InstrumentSettings(process={"atmospheric_pressure": 10.1})
        },
        deployments={
            "243188_20260809_0304": DeploymentSettings(
                process={"atmospheric_pressure": 10.5}
            )
        },
    )

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        settings,
    )

    assert captured["process_settings"].atmospheric_pressure == 10.5
    assert captured["atmospheric_pressure"] == 10.5


def test_process_deployment_applies_ct_lag_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A [process.ct_lag] override reaches the resolved ProcessSettings."""
    captured = _stub_pipeline(monkeypatch, serial_number="208532")
    settings = _settings(
        tmp_path,
        instruments={
            "208532": InstrumentSettings(process={"ct_lag": {"enabled": True}})
        },
    )

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        settings,
    )

    assert captured["process_settings"].ct_lag.enabled is True


def test_process_deployment_applies_derived_variables_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A [process.derived_variables] override reaches ProcessSettings."""
    captured = _stub_pipeline(monkeypatch, serial_number="208532")
    settings = _settings(
        tmp_path,
        instruments={
            "208532": InstrumentSettings(
                process={"derived_variables": {"sound_speed": True}}
            )
        },
    )

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        settings,
    )

    assert captured["process_settings"].derived_variables.sound_speed is True


def test_process_deployment_applies_despike_channel_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A [process.channels.<name>.despiking] override reaches settings."""
    captured = _stub_pipeline(monkeypatch, serial_number="208532")
    settings = _settings(
        tmp_path,
        instruments={
            "208532": InstrumentSettings(
                process={
                    "channels": {
                        "practical_salinity": {
                            "despike": True,
                            "despiking": {"fit_percentile": 80.0},
                        }
                    }
                }
            )
        },
    )

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        settings,
    )

    assert captured["process_settings"].channels == {
        "practical_salinity": ChannelSettings(
            despike=True,
            despiking=DespikeChannelOverride(fit_percentile=80.0),
        )
    }


def test_process_deployment_applies_start_end_time_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A deployment start_time/end_time override reaches RSK.readdata."""
    captured = _stub_pipeline(monkeypatch, serial_number="208532")
    start = datetime.datetime(2026, 8, 9)
    end = datetime.datetime(2026, 8, 10)
    settings = _settings(
        tmp_path,
        deployments={
            "243188_20260809_0304": DeploymentSettings(
                process={"start_time": start, "end_time": end}
            )
        },
    )

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        settings,
    )

    assert captured["readdata_calls"] == [
        (np.datetime64(start), np.datetime64(end))
    ]


def test_process_deployment_without_start_end_time_reads_unbounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no start_time/end_time set, readdata is called with (None, None)."""
    captured = _stub_pipeline(monkeypatch, serial_number="208532")

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        _settings(tmp_path),
    )

    assert captured["readdata_calls"] == [(None, None)]


def test_process_deployment_calls_derived_variables_then_save_per_profile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Extracts every cast, derives variables once, then saves each profile."""
    _stub_pipeline(monkeypatch, serial_number="208532")
    dataset = _real_deployment_dataset(10)

    def fake_build_dataset(
        rsk,
        file,
        project,
        read_channels=None,
        start_time=None,
        end_time=None,
        sources=None,
    ):
        return dataset

    monkeypatch.setattr(process_module, "build_dataset", fake_build_dataset)
    profiles = _two_profiles(10)
    monkeypatch.setattr(
        process_module, "find_profiles", lambda dataset, settings: profiles
    )

    derived_variables_calls: list[list[Dataset]] = []
    save_profile_calls: list[tuple] = []

    monkeypatch.setattr(
        process_module,
        "compute_variables",
        _profile_compute_variables_spy(derived_variables_calls),
    )

    def fake_save_profile(*args):
        save_profile_calls.append((args[1], args[2]))
        return _fake_save_profile(*args)

    monkeypatch.setattr(process_module, "save_profile", fake_save_profile)

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        _settings(tmp_path),
    )

    assert len(derived_variables_calls) == 1
    assert [pd.length for pd in derived_variables_calls[0]] == [5, 5]
    assert [index for (_, index) in save_profile_calls] == [0, 1]


def test_process_deployment_direction_both_splits_into_two_profiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """direction="both" writes the downcast and upcast as two profiles.

    Uses a profile with a real (non-empty) dwell between down_end and
    up_start, and asserts neither extracted profile is as long as the
    full down_start:up_end span would be -- proving the dwell itself was
    excluded, not just that two profiles were produced.
    """
    _stub_pipeline(monkeypatch, serial_number="208532")
    dataset = _real_deployment_dataset(12)

    def fake_build_dataset(
        rsk,
        file,
        project,
        read_channels=None,
        start_time=None,
        end_time=None,
        sources=None,
    ):
        return dataset

    monkeypatch.setattr(process_module, "build_dataset", fake_build_dataset)
    profile = Profile(down_start=0, down_end=4, up_start=6, up_end=10)
    monkeypatch.setattr(
        process_module, "find_profiles", lambda dataset, settings: [profile]
    )

    derived_variables_calls: list[list[Dataset]] = []

    monkeypatch.setattr(
        process_module,
        "compute_variables",
        _profile_compute_variables_spy(derived_variables_calls),
    )

    settings = _settings(tmp_path)
    settings.process.profiles.direction = "both"

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        settings,
    )

    assert [pd.length for pd in derived_variables_calls[0]] == [4, 4]


def test_process_deployment_passes_resolved_spans_to_ct_lag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """process_ct_lag receives the resolved output spans, not the full cycle.

    With direction="down" (the default), the dwell between down_end and
    up_start, and the upcast itself, must be excluded from the span
    handed to process_ct_lag -- it should only ever see the same data
    that will actually be written out as a profile.
    """
    _stub_pipeline(monkeypatch, serial_number="208532")
    dataset = _real_deployment_dataset(12)

    def fake_build_dataset(
        rsk,
        file,
        project,
        read_channels=None,
        start_time=None,
        end_time=None,
        sources=None,
    ):
        return dataset

    monkeypatch.setattr(process_module, "build_dataset", fake_build_dataset)
    profile = Profile(down_start=0, down_end=4, up_start=6, up_end=10)
    monkeypatch.setattr(
        process_module, "find_profiles", lambda dataset, settings: [profile]
    )

    ct_lag_calls: list[list[slice]] = []
    monkeypatch.setattr(
        process_module,
        "process_ct_lag",
        lambda dataset, spans, settings: (
            ct_lag_calls.append(spans),
            dataset,
        )[1],
    )

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        _settings(tmp_path),
    )

    assert ct_lag_calls == [[slice(0, 4)]]


def test_process_deployment_opens_external_geolocation_dataset_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The external geolocation dataset is opened once per deployment."""
    _stub_pipeline(monkeypatch, serial_number="208532")
    dataset = _real_deployment_dataset(10)

    def fake_build_dataset(
        rsk,
        file,
        project,
        read_channels=None,
        start_time=None,
        end_time=None,
        sources=None,
    ):
        return dataset

    monkeypatch.setattr(process_module, "build_dataset", fake_build_dataset)
    monkeypatch.setattr(
        process_module,
        "find_profiles",
        lambda dataset, settings: _two_profiles(10),
    )
    open_calls: list = []
    close_calls: list = []

    class _FakeExternalDataset:
        def close(self) -> None:
            close_calls.append(1)

    def fake_open_dataset(path):
        open_calls.append(path)
        return _FakeExternalDataset()

    monkeypatch.setattr(process_module.xr, "open_dataset", fake_open_dataset)

    settings = _settings(tmp_path)
    settings.process.geolocation = GeolocationSettings(
        external_dataset_path="gps.nc"
    )

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        settings,
    )

    assert len(open_calls) == 1
    assert len(close_calls) == 1


def test_process_deployment_attaches_geolocation_before_derived_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """sea_pressure, then geolocation, then the per-profile derived outputs."""
    _stub_pipeline(monkeypatch, serial_number="208532")
    dataset = _real_deployment_dataset(10)

    def fake_build_dataset(
        rsk,
        file,
        project,
        read_channels=None,
        start_time=None,
        end_time=None,
        sources=None,
    ):
        return dataset

    monkeypatch.setattr(process_module, "build_dataset", fake_build_dataset)
    monkeypatch.setattr(
        process_module,
        "find_profiles",
        lambda dataset, settings: _two_profiles(10),
    )

    calls: list[str] = []

    def fake_attach_geolocation_to_profiles(
        profiles, geolocation, external_dataset
    ):
        calls.append("attach_geolocation_to_profiles")
        return profiles

    def fake_compute_variables(datasets, outputs, despike=None, sources=None):
        names = ",".join(output.name for output in outputs)
        calls.append(f"compute_variables[{names}]")
        return datasets

    monkeypatch.setattr(
        process_module,
        "attach_geolocation_to_profiles",
        fake_attach_geolocation_to_profiles,
    )
    monkeypatch.setattr(
        process_module, "compute_variables", fake_compute_variables
    )

    process_deployment(
        tmp_path / "rsk" / "243188_20260809_0304.rsk",
        tmp_path / "profiles",
        _settings(tmp_path),
    )

    settings = _settings(tmp_path)
    derived_names = ",".join(
        output.name
        for output in resolve_variable_settings(
            settings.process
        ).derived_outputs
    )
    assert calls == [
        "compute_variables[sea_pressure]",
        "attach_geolocation_to_profiles",
        f"compute_variables[{derived_names}]",
    ]
