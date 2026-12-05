"""Tests for ctd_processing.process.derived_variables."""

from collections import Counter
from collections.abc import Callable
from typing import Any

import gsw
import numpy as np
import pytest

from ctd_processing.config import DerivedVariablesSettings, DespikeSettings
from ctd_processing.logging_utils import VERBOSE
from ctd_processing.process.channel import Channel
from ctd_processing.process.dataset import Dataset
from ctd_processing.process.derived_variables import compute_variables
from ctd_processing.variables import catalog
from ctd_processing.variables.model import (
    CFMetadata,
    DerivedVariable,
    MetadataVariable,
    RawVariable,
)

_LOGGER = "ctd_processing.process.derived_variables"

# ---------------------------------------------------------------------------
# A toy graph, independent of the real catalog and of gsw:
#
#   X (raw) --> A = 2x --> B = a + 1
#                     \--> C = a * lat   (LAT is a metadata variable)
#   Y (raw) --> D = y + 1
# ---------------------------------------------------------------------------

_META = CFMetadata(units="1", long_name="Toy")
_CALLS: Counter[str] = Counter()


def _counting(name: str, function: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap `function` so each call increments `_CALLS[name]`."""

    def wrapper(*args: Any) -> Any:
        _CALLS[name] += 1
        return function(*args)

    return wrapper


X = RawVariable(
    name="x", cf_metadata=_META, source_name="x", source_units=frozenset()
)
Y = RawVariable(
    name="y", cf_metadata=_META, source_name="y", source_units=frozenset()
)
LAT = MetadataVariable(name="lat", cf_metadata=_META)
A = DerivedVariable(
    name="a",
    cf_metadata=_META,
    compute=_counting("a", lambda x: 2 * x),
    dependencies=(X,),
)
B = DerivedVariable(
    name="b",
    cf_metadata=_META,
    compute=_counting("b", lambda a: a + 1),
    dependencies=(A,),
)
C = DerivedVariable(
    name="c",
    cf_metadata=_META,
    compute=_counting("c", lambda a, lat: a * lat),
    dependencies=(A, LAT),
)
D = DerivedVariable(
    name="d",
    cf_metadata=_META,
    compute=_counting("d", lambda y: y + 1),
    dependencies=(Y,),
)


@pytest.fixture(autouse=True)
def _reset_calls() -> None:
    """Reset the toy graph's call counters before every test."""
    _CALLS.clear()


def _toy(
    x: list[float] | None = None,
    y: list[float] | None = None,
    lat: float | None = 3.0,
) -> Dataset:
    """Build a toy dataset holding `x`, `y` and `lat` where given."""
    n = len(x) if x is not None else len(y) if y is not None else 3
    dataset = Dataset(time=Channel(data=np.arange(float(n))))
    if x is not None:
        dataset.add_channel(X, Channel(data=np.array(x, dtype=float)))
    if y is not None:
        dataset.add_channel(Y, Channel(data=np.array(y, dtype=float)))
    if lat is not None:
        dataset.metadata[LAT.name] = lat
    return dataset


def test_only_requested_outputs_become_channels() -> None:
    """An intermediate is computed but not added as a channel."""
    dataset = _toy(x=[1.0, 2.0, 3.0])

    compute_variables([dataset], [B])

    np.testing.assert_array_equal(dataset.channels[B].data, [3.0, 5.0, 7.0])
    assert A not in dataset.channels


def test_unreachable_variables_are_never_computed_or_required() -> None:
    """Asking for B needs neither Y nor LAT, and never computes D or C."""
    dataset = _toy(x=[1.0, 2.0, 3.0], lat=None)

    compute_variables([dataset], [B])

    assert _CALLS == Counter({"a": 1, "b": 1})


def test_shared_intermediate_is_computed_once() -> None:
    """A dependency shared by two outputs is evaluated once per dataset."""
    dataset = _toy(x=[1.0, 2.0, 3.0])

    compute_variables([dataset], [B, C])

    assert _CALLS["a"] == 1
    np.testing.assert_array_equal(dataset.channels[C].data, [6.0, 12.0, 18.0])


def test_existing_intermediate_channel_is_reused() -> None:
    """A derived dependency already present is read, not recomputed."""
    dataset = _toy(x=None, y=[0.0, 0.0, 0.0])
    dataset.add_channel(A, Channel(data=np.array([10.0, 20.0, 30.0])))

    compute_variables([dataset], [B])

    assert _CALLS["a"] == 0
    np.testing.assert_array_equal(dataset.channels[B].data, [11.0, 21.0, 31.0])


def test_requested_output_is_recomputed_and_overwritten() -> None:
    """A requested output already present is recomputed and replaced."""
    dataset = _toy(x=[1.0, 2.0, 3.0])
    dataset.add_channel(A, Channel(data=np.zeros(3)))

    compute_variables([dataset], [A])

    assert _CALLS["a"] == 1
    np.testing.assert_array_equal(dataset.channels[A].data, [2.0, 4.0, 6.0])


def test_nothing_requested_does_nothing() -> None:
    """No outputs: no input checks, no computation, no history entry."""
    dataset = Dataset(time=Channel(data=np.arange(3.0)))
    history_before = list(dataset.history)

    compute_variables([dataset], [])

    assert dataset.history == history_before
    assert not _CALLS


def test_missing_channel_input_raises_naming_input_and_outputs() -> None:
    """A missing raw input names itself and every output needing it."""
    dataset = _toy(x=None, y=[1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match=r"Cannot compute b, c: .* no x"):
        compute_variables([dataset], [B, C, D])
    assert not _CALLS


def test_missing_metadata_input_raises() -> None:
    """A missing metadata input is reported as missing from metadata."""
    dataset = _toy(x=[1.0, 2.0, 3.0], lat=None)

    with pytest.raises(ValueError, match=r"Cannot compute c: .*metadata.*lat"):
        compute_variables([dataset], [B, C])


def test_input_missing_from_any_dataset_raises() -> None:
    """Every dataset must hold every input that is read."""
    with pytest.raises(ValueError, match="no x"):
        compute_variables([_toy(x=[1.0]), _toy(x=None, y=[1.0])], [A])


def test_records_one_history_entry_and_logs_adds(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each dataset gets one history entry; each add is logged at VERBOSE."""
    caplog.set_level(VERBOSE, logger=_LOGGER)
    dataset = _toy(x=[1.0, 2.0, 3.0])

    compute_variables([dataset], [B, C])

    assert dataset.history[-1] == "computed derived variables: b, c"
    messages = [record.getMessage() for record in caplog.records]
    assert "added channel 'b'" in messages
    assert "added channel 'c'" in messages


# ---------------------------------------------------------------------------
# Despiking.
# ---------------------------------------------------------------------------

_ABSOLUTE_DESPIKE = DespikeSettings(
    reference_window_length=3,
    rejection_method="absolute_threshold",
    rejection_threshold=10.0,
)
_SPIKED = [1.0, 1.01, 100.0, 0.99, 1.02]


def test_despike_runs_before_downstream_use() -> None:
    """A despiked intermediate passes NaN, not its spike, downstream."""
    dataset = _toy(x=_SPIKED)

    compute_variables([dataset], [B], {A: _ABSOLUTE_DESPIKE})

    assert np.isnan(dataset.channels[B].data[2])
    assert any("despiked a: 1 point(s)" in h for h in dataset.history)


def test_without_despike_the_spike_propagates() -> None:
    """Control for the test above: the spike would otherwise reach B."""
    dataset = _toy(x=_SPIKED)

    compute_variables([dataset], [B])

    assert dataset.channels[B].data[2] == 201.0


def test_despike_pools_across_datasets_but_records_own_counts() -> None:
    """One threshold for all datasets; only a dataset with a spike records."""
    spiked, clean = _toy(x=_SPIKED), _toy(x=[1.0, 1.01, 1.0, 0.99, 1.02])

    compute_variables([spiked, clean], [A], {A: _ABSOLUTE_DESPIKE})

    assert np.isnan(spiked.channels[A].data[2])
    assert not np.isnan(clean.channels[A].data).any()
    assert any("despiked a: 1 point(s)" in h for h in spiked.history)
    assert not any("despiked a" in h for h in clean.history)


def test_despike_logs_zero_count(caplog: pytest.LogCaptureFixture) -> None:
    """A 0-count VERBOSE record is logged even when nothing was replaced."""
    caplog.set_level(VERBOSE, logger=_LOGGER)
    dataset = _toy(x=[1.0, 2.0, 3.0])

    compute_variables([dataset], [A], {A: _ABSOLUTE_DESPIKE})

    messages = [record.getMessage() for record in caplog.records]
    assert any(m.startswith("despiked a: 0 point(s)") for m in messages)


def test_unneeded_intermediate_is_never_despiked() -> None:
    """A despike entry for a variable nothing needs never runs."""
    dataset = _toy(x=[1.0, 2.0, 3.0, 4.0, 5.0], y=_SPIKED)

    compute_variables([dataset], [D], {A: _ABSOLUTE_DESPIKE})

    assert _CALLS["a"] == 0
    assert not any("despiked a" in h for h in dataset.history)


# ---------------------------------------------------------------------------
# The real catalog.
# ---------------------------------------------------------------------------

_FLAGS = tuple(DerivedVariablesSettings.model_fields)


def _profile(n: int = 5, *, oxygen: bool = False) -> Dataset:
    """Build a realistic profile with every input the catalog can need."""
    dataset = Dataset(time=Channel(data=np.arange(float(n))))
    dataset.add_channel(
        catalog.ELECTRICAL_CONDUCTIVITY,
        Channel(data=np.linspace(40.0, 42.0, n)),
    )
    dataset.add_channel(
        catalog.TEMPERATURE, Channel(data=np.linspace(12.0, 10.0, n))
    )
    dataset.add_channel(
        catalog.SEA_PRESSURE, Channel(data=np.linspace(1.0, 50.0, n))
    )
    if oxygen:
        dataset.add_channel(
            catalog.DISSOLVED_OXYGEN_SATURATION,
            Channel(data=np.full(n, 95.0)),
        )
    dataset.metadata[catalog.LATITUDE.name] = 45.0
    dataset.metadata[catalog.LONGITUDE.name] = -125.0
    return dataset


def _outputs(**flags: bool) -> tuple[DerivedVariable, ...]:
    """Map `DerivedVariablesSettings` flags to their derived variables."""
    from ctd_processing.config import DERIVED_OUTPUT_FLAGS

    settings = DerivedVariablesSettings(
        **{field: flags.get(field, False) for field in _FLAGS}
    )
    return tuple(
        DERIVED_OUTPUT_FLAGS[field]
        for field in _FLAGS
        if getattr(settings, field)
    )


def test_default_outputs_match_direct_gsw_calls() -> None:
    """The default outputs agree with calling gsw directly."""
    from ctd_processing.config import DERIVED_OUTPUT_FLAGS

    defaults = DerivedVariablesSettings()
    outputs = [DERIVED_OUTPUT_FLAGS[f] for f in _FLAGS if getattr(defaults, f)]
    profile = _profile()
    c = profile.channels[catalog.ELECTRICAL_CONDUCTIVITY].data.copy()
    t = profile.channels[catalog.TEMPERATURE].data.copy()
    p = profile.channels[catalog.SEA_PRESSURE].data.copy()

    compute_variables([profile], outputs)

    sp = gsw.SP_from_C(c, t, p)
    sa = gsw.SA_from_SP(sp, p, -125.0, 45.0)
    ct = gsw.CT_from_t(sa, t, p)
    channels = profile.channels
    np.testing.assert_allclose(channels[catalog.PRACTICAL_SALINITY].data, sp)
    np.testing.assert_allclose(channels[catalog.ABSOLUTE_SALINITY].data, sa)
    np.testing.assert_allclose(
        channels[catalog.CONSERVATIVE_TEMPERATURE].data, ct
    )
    np.testing.assert_allclose(
        channels[catalog.DENSITY_ANOMALY].data, gsw.sigma0(sa, ct)
    )
    np.testing.assert_allclose(channels[catalog.Z].data, gsw.z_from_p(p, 45.0))


def test_reported_scenario_salinity_off_needs_no_conductivity() -> None:
    """With only z enabled, no conductivity/temperature is needed or used.

    The reported issue: the salinity chain used to be required and
    computed unconditionally, even when only profiles (and z) were wanted.
    """
    profile = _profile()
    profile.remove_channel(catalog.ELECTRICAL_CONDUCTIVITY)
    profile.remove_channel(catalog.TEMPERATURE)

    compute_variables([profile], _outputs(z=True))

    assert set(profile.channels) == {catalog.SEA_PRESSURE, catalog.Z}


def test_density_without_salinity_outputs_keeps_only_density() -> None:
    """Salinity is still computed internally when a density output needs it."""
    profile = _profile()

    compute_variables([profile], _outputs(potential_density=True))

    added = set(profile.channels) - set(_profile().channels)
    assert added == {catalog.DENSITY_ANOMALY}


@pytest.mark.parametrize("flag", _FLAGS)
def test_each_flag_alone_adds_exactly_its_channel(flag: str) -> None:
    """Each output, alone, adds exactly one channel to a full profile."""
    profile = _profile(oxygen=True)
    before = set(profile.channels)
    (output,) = _outputs(**{flag: True})

    compute_variables([profile], [output])

    assert set(profile.channels) - before == {output}


def test_oxygen_without_saturation_channel_raises() -> None:
    """Oxygen concentration names the missing saturation channel."""
    with pytest.raises(ValueError, match="dissolved_oxygen_saturation"):
        compute_variables([_profile()], _outputs(oxygen_concentration=True))


def test_position_only_required_when_used() -> None:
    """Practical salinity alone needs no latitude/longitude."""
    profile = _profile()
    del profile.metadata[catalog.LATITUDE.name]
    del profile.metadata[catalog.LONGITUDE.name]

    compute_variables([profile], _outputs(practical_salinity=True))

    assert catalog.PRACTICAL_SALINITY in profile.channels
    with pytest.raises(ValueError, match="latitude"):
        compute_variables([profile], _outputs(z=True))


def test_sea_pressure_is_absolute_pressure_minus_atmospheric() -> None:
    """SEA_PRESSURE subtracts the recorded atmospheric pressure."""
    dataset = Dataset(time=Channel(data=np.arange(3.0)))
    dataset.add_channel(
        catalog.ABSOLUTE_PRESSURE, Channel(data=np.array([10.0, 15.0, 20.0]))
    )
    dataset.metadata[catalog.ATMOSPHERIC_PRESSURE_REFERENCE.name] = 10.0

    compute_variables([dataset], [catalog.SEA_PRESSURE])

    np.testing.assert_allclose(
        dataset.channels[catalog.SEA_PRESSURE].data, [0.0, 5.0, 10.0]
    )


def test_sea_pressure_requires_atmospheric_pressure_metadata() -> None:
    """Without the atmospheric pressure in metadata, SEA_PRESSURE raises."""
    dataset = Dataset(time=Channel(data=np.arange(3.0)))
    dataset.add_channel(
        catalog.ABSOLUTE_PRESSURE, Channel(data=np.array([10.0, 15.0, 20.0]))
    )

    with pytest.raises(ValueError, match="atmospheric_pressure"):
        compute_variables([dataset], [catalog.SEA_PRESSURE])
