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
    MaybeRawVariable,
    MetadataVariable,
    RawVariable,
    Sources,
    UnsatisfiedDependency,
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
# A toy read-or-derive pair: P and Q, each either read or derived from the
# other's raw component (P = Q + 10, Q = P - 10), and E = 2p downstream.
# ---------------------------------------------------------------------------

P_RAW = RawVariable(
    name="p", cf_metadata=_META, source_name="p", source_units=frozenset()
)
Q_RAW = RawVariable(
    name="q", cf_metadata=_META, source_name="q", source_units=frozenset()
)
P = MaybeRawVariable(
    raw=P_RAW,
    derived=DerivedVariable(
        name="p",
        cf_metadata=_META,
        compute=_counting("p", lambda q: q + 10),
        dependencies=(Q_RAW,),
    ),
)
Q = MaybeRawVariable(
    raw=Q_RAW,
    derived=DerivedVariable(
        name="q",
        cf_metadata=_META,
        compute=_counting("q", lambda p: p - 10),
        dependencies=(P_RAW,),
    ),
)
E = DerivedVariable(
    name="e",
    cf_metadata=_META,
    compute=_counting("e", lambda p: 2 * p),
    dependencies=(P,),
)


def _pq_dataset(**channels: list[float]) -> Dataset:
    """Build a dataset holding the given read-or-derive channels (`p`, `q`)."""
    variables = {"p": P, "q": Q}
    n = len(next(iter(channels.values())))
    dataset = Dataset(time=Channel(data=np.arange(float(n))))
    for name, data in channels.items():
        dataset.add_channel(variables[name], Channel(data=np.array(data)))
    return dataset


def test_read_or_derive_read_raw_feeds_downstream() -> None:
    """With P read, E is computed from P's channel."""
    dataset = _pq_dataset(p=[1.0, 2.0])

    compute_variables([dataset], [E], sources={P: P.raw, Q: None})

    np.testing.assert_array_equal(dataset.channels[E].data, [2.0, 4.0])
    assert _CALLS["p"] == 0


def test_read_or_derive_derived_from_other_raw() -> None:
    """With P derived, it is computed from Q's channel, keyed by P."""
    dataset = _pq_dataset(q=[1.0, 2.0])

    compute_variables([dataset], [P, E], sources={P: P.derived, Q: Q.raw})

    np.testing.assert_array_equal(dataset.channels[P].data, [11.0, 12.0])
    np.testing.assert_array_equal(dataset.channels[E].data, [22.0, 24.0])
    assert set(dataset.channels) == {Q, P, E}


def test_read_or_derive_downstream_without_output_keeps_it_internal() -> None:
    """A derived P that is only needed by E is not added as a channel."""
    dataset = _pq_dataset(q=[1.0, 2.0])

    compute_variables([dataset], [E], sources={P: P.derived, Q: Q.raw})

    assert P not in dataset.channels
    np.testing.assert_array_equal(dataset.channels[E].data, [22.0, 24.0])


def test_read_or_derive_missing_raw_channel_names_it() -> None:
    """A read P missing from the dataset names P and that it is read."""
    dataset = _pq_dataset(q=[1.0, 2.0])

    with pytest.raises(
        ValueError, match="no p channel .*configured to be read"
    ):
        compute_variables([dataset], [E], sources={P: P.raw, Q: Q.raw})


@pytest.mark.parametrize(
    "sources",
    [{P: None, Q: Q.raw}, {P: P.derived, Q: Q.derived}],
    ids=["skipped", "derived-from-derived"],
)
def test_read_or_derive_unsatisfiable_raises(sources: Sources) -> None:
    """A skipped P, or P derived from a derived Q, cannot be provided."""
    dataset = _pq_dataset(q=[1.0, 2.0])

    with pytest.raises(UnsatisfiedDependency):
        compute_variables([dataset], [E], sources=sources)


def test_read_or_derive_output_must_be_derived() -> None:
    """Asking to compute a read-or-derive variable that is read is an error."""
    dataset = _pq_dataset(p=[1.0, 2.0])

    with pytest.raises(ValueError, match="not configured to be derived"):
        compute_variables([dataset], [P], sources={P: P.raw, Q: None})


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


def _profile(n: int = 5, *, oxygen: MaybeRawVariable | None = None) -> Dataset:
    """Build a realistic profile with every input the catalog can need.

    `oxygen`, if given, is the read-or-derive oxygen variable to add a
    measured channel for (95% saturation, or 250 umol/L).
    """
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
    if oxygen is catalog.DISSOLVED_OXYGEN_SATURATION:
        dataset.add_channel(oxygen, Channel(data=np.full(n, 95.0)))
    elif oxygen is catalog.DISSOLVED_OXYGEN_CONCENTRATION:
        dataset.add_channel(oxygen, Channel(data=np.full(n, 250.0)))
    dataset.metadata[catalog.LATITUDE.name] = 45.0
    dataset.metadata[catalog.LONGITUDE.name] = -125.0
    return dataset


def _outputs(**flags: bool) -> tuple[DerivedVariable | MaybeRawVariable, ...]:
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


_CONCENTRATION = catalog.DISSOLVED_OXYGEN_CONCENTRATION
_SATURATION = catalog.DISSOLVED_OXYGEN_SATURATION
_FROM_SATURATION: Sources = {
    _CONCENTRATION: _CONCENTRATION.derived,
    _SATURATION: _SATURATION.raw,
}
_FROM_CONCENTRATION: Sources = {
    _CONCENTRATION: _CONCENTRATION.raw,
    _SATURATION: _SATURATION.derived,
}
# flag -> (measured oxygen channel, sources) for the read-or-derive outputs.
_OXYGEN_CASES: dict[str, tuple[MaybeRawVariable, Sources]] = {
    "dissolved_oxygen_concentration": (_SATURATION, _FROM_SATURATION),
    "dissolved_oxygen_saturation": (_CONCENTRATION, _FROM_CONCENTRATION),
    "oxygen_per_unit_mass": (
        _CONCENTRATION,
        {_CONCENTRATION: _CONCENTRATION.raw, _SATURATION: None},
    ),
}


@pytest.mark.parametrize("flag", _FLAGS)
def test_each_flag_alone_adds_exactly_its_channel(flag: str) -> None:
    """Each output, alone, adds exactly one channel to a full profile."""
    oxygen, sources = _OXYGEN_CASES.get(flag, (None, {}))
    profile = _profile(oxygen=oxygen)
    before = set(profile.channels)
    (output,) = _outputs(**{flag: True})

    compute_variables([profile], [output], sources=sources)

    assert set(profile.channels) - before == {output}


def test_oxygen_concentration_without_saturation_channel_raises() -> None:
    """Deriving concentration names the missing saturation channel."""
    with pytest.raises(
        ValueError, match="no dissolved_oxygen_saturation channel"
    ):
        compute_variables(
            [_profile()], [_CONCENTRATION], sources=_FROM_SATURATION
        )


def test_oxygen_concentration_matches_gsw_solubility() -> None:
    """Concentration = saturation x O2sol x potential density / 1000."""
    profile = _profile(oxygen=_SATURATION)
    c = profile.channels[catalog.ELECTRICAL_CONDUCTIVITY].data
    t = profile.channels[catalog.TEMPERATURE].data
    p = profile.channels[catalog.SEA_PRESSURE].data
    sa = gsw.SA_from_SP(gsw.SP_from_C(c, t, p), p, -125.0, 45.0)
    ct = gsw.CT_from_t(sa, t, p)
    expected = (
        0.95 * gsw.O2sol(sa, ct, p, -125.0, 45.0) * gsw.rho(sa, ct, 0) / 1000
    )

    compute_variables([profile], [_CONCENTRATION], sources=_FROM_SATURATION)

    np.testing.assert_allclose(
        profile.channels[_CONCENTRATION].data, expected, rtol=1e-12
    )


def test_oxygen_saturation_concentration_round_trip() -> None:
    """Saturation -> concentration -> saturation recovers the input."""
    forward = _profile(oxygen=_SATURATION)
    compute_variables([forward], [_CONCENTRATION], sources=_FROM_SATURATION)
    backward = _profile(oxygen=None)
    backward.add_channel(
        _CONCENTRATION,
        Channel(data=forward.channels[_CONCENTRATION].data.copy()),
    )

    compute_variables([backward], [_SATURATION], sources=_FROM_CONCENTRATION)

    np.testing.assert_allclose(backward.channels[_SATURATION].data, 95.0)


def test_oxygen_per_unit_mass_is_the_same_from_either_source() -> None:
    """oxygen_per_unit_mass agrees whether concentration is read or derived."""
    derived = _profile(oxygen=_SATURATION)
    compute_variables(
        [derived],
        [_CONCENTRATION, catalog.OXYGEN_PER_UNIT_MASS],
        sources=_FROM_SATURATION,
    )
    read = _profile(oxygen=None)
    read.add_channel(
        _CONCENTRATION,
        Channel(data=derived.channels[_CONCENTRATION].data.copy()),
    )

    compute_variables(
        [read],
        [catalog.OXYGEN_PER_UNIT_MASS],
        sources={_CONCENTRATION: _CONCENTRATION.raw, _SATURATION: None},
    )

    np.testing.assert_allclose(
        read.channels[catalog.OXYGEN_PER_UNIT_MASS].data,
        derived.channels[catalog.OXYGEN_PER_UNIT_MASS].data,
    )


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


@pytest.mark.requires_example_data
def test_oxygen_concentration_agrees_with_pyrsktools(
    example_rsk_path_oxygen,
) -> None:
    """Derived concentration agrees with pyrsktools' Weiss (1970) to ~0.5%.

    pyrsktools' ``deriveO2`` derives umol/L concentration from the same
    measured saturation, using the Weiss equation with Ruskin's practical
    salinity; this package uses gsw.O2sol (Garcia & Gordon / Benson &
    Krause) and potential density, so the two differ only slightly.
    """
    import pyrsktools

    with pyrsktools.RSK(str(example_rsk_path_oxygen)) as rsk:
        rsk.readdata()
        rsk.derivesalinity()
        rsk.deriveO2(toDerive="concentration", unit="µmol/l")
        data = rsk.data
    keep = slice(None, None, 50)
    profile = Dataset(time=Channel(data=data["timestamp"][keep]))
    for variable, source in [
        (catalog.ELECTRICAL_CONDUCTIVITY, "conductivity"),
        (catalog.TEMPERATURE, "temperature"),
        (_SATURATION, "dissolved_o2_saturation"),
    ]:
        profile.add_channel(
            variable, Channel(data=data[source][keep].astype(float))
        )
    profile.add_channel(
        catalog.SEA_PRESSURE,
        Channel(data=data["pressure"][keep].astype(float) - 10.1325),
    )
    profile.metadata[catalog.LATITUDE.name] = 45.0
    profile.metadata[catalog.LONGITUDE.name] = -125.0

    compute_variables([profile], [_CONCENTRATION], sources=_FROM_SATURATION)

    ours = profile.channels[_CONCENTRATION].data
    theirs = data["dissolved_o2_concentration"][keep]
    valid = np.isfinite(ours) & np.isfinite(theirs) & (theirs > 1.0)
    assert valid.sum() > 10
    np.testing.assert_allclose(ours[valid], theirs[valid], rtol=5e-3)
