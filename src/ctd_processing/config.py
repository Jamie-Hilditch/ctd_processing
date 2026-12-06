"""Configuration model and loading utilities for ctd_processing."""

import datetime
import logging
import tomllib
import types
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

from ctd_processing.variables import catalog
from ctd_processing.variables.catalog import VARIABLES
from ctd_processing.variables.model import (
    ChannelVariable,
    DerivedVariable,
    MaybeRawVariable,
    RawVariable,
    ReadableVariable,
    Sources,
    UnsatisfiedDependency,
    Variable,
    resolve,
)

logger = logging.getLogger(__name__)


def _check_output_dtype(value: str) -> None:
    """Validate that `value` names a floating-point numpy dtype.

    Parameters
    ----------
    value : str
        A dtype name, e.g. ``"float32"``.

    Raises
    ------
    ValueError
        If `value` is not a valid numpy dtype name, or names a
        non-floating dtype (e.g. an integer type) -- every channel this
        package writes holds a continuous physical quantity, so casting
        it to a non-floating dtype would silently truncate it.
    """
    try:
        dtype = np.dtype(value)
    except TypeError as exc:
        raise ValueError(
            f"output_dtype {value!r} is not a valid numpy dtype."
        ) from exc
    if not np.issubdtype(dtype, np.floating):
        raise ValueError(
            f"output_dtype must be a floating-point dtype; got {value!r}."
        )


class ProjectSettings(BaseModel):
    """Project-level metadata attached to every output file.

    Attributes
    ----------
    name : str
        Human-readable name for this project. Intended to be attached
        to every output file's metadata (e.g. as a CF global attribute).
        Defaults to ``"my_ctd_processing_project"``.
    """

    model_config = ConfigDict(extra="forbid")

    name: str = "my_ctd_processing_project"


class PathsSettings(BaseModel):
    """Directory locations for a ctd_processing project's pipeline stages.

    Attributes
    ----------
    rsk_directory : pathlib.Path
        Directory containing the raw ``.rsk`` deployment files to
        process. Required; there is no default. May be given as a
        relative or absolute path; :func:`load_settings` resolves a
        relative path against the directory containing the loaded
        config file (or the current working directory if none was
        given). ``process`` resolves ``--target`` filenames relative to
        this directory, or auto-discovers every top-level ``*.rsk``
        file inside it when no target is given. Existence of the
        directory is validated by the CLI at call time, not by this
        model.
    profiles_directory : pathlib.Path
        Directory for extracted profile files produced from
        `rsk_directory` deployments. Required; there is no default.
        Resolved the same way as `rsk_directory`.
    binned_directory : pathlib.Path
        Directory for pressure/depth-binned profile files produced from
        `profiles_directory`. Required; there is no default. Resolved
        the same way as `rsk_directory`. ``concatenate`` resolves
        ``--target`` filenames relative to this directory too, or
        auto-discovers every top-level binned file inside it (matching
        ``bin.output_format``'s extension) when no target is given.
    concatenated_file : pathlib.Path or None
        File ``concatenate`` writes its single, deduplicated,
        time-ordered CF-compliant netCDF output to. Optional; defaults
        to ``None``, meaning ``concatenate`` cannot run -- unlike every
        other field here, there is no valid "do nothing" behavior for a
        command whose entire job is to produce this one file, so it
        must be set explicitly before ``concatenate`` is used. Resolved
        the same way as `rsk_directory` when given.
    log_file : pathlib.Path or None
        File to write log records below ``ERROR`` level to. Optional;
        defaults to ``None``, meaning no such file is written. Resolved
        the same way as `rsk_directory` when given.
    error_log_file : pathlib.Path or None
        File to write log records at ``ERROR`` level and above to.
        Optional; defaults to ``None``, meaning no such file is
        written. Resolved the same way as `rsk_directory` when given.
    """

    model_config = ConfigDict(extra="forbid")

    rsk_directory: Path
    profiles_directory: Path
    binned_directory: Path
    concatenated_file: Path | None = None
    log_file: Path | None = None
    error_log_file: Path | None = None


class RawChannelSettings(BaseModel):
    """Per-raw-channel processing settings.

    Attributes
    ----------
    remove_holds : bool
        Whether to remove "held" (repeated-value) stretches from this
        channel's data before further processing. Defaults to ``True``.
    shift : int or None
        Number of samples to shift this channel's data by, e.g. to
        correct a known sensor response lag relative to the other
        channels. Follows pandas' ``Series.shift(periods=shift)``
        convention: a positive value delays the channel (each sample
        takes the value from `shift` samples earlier, leaving the first
        `shift` samples as NaN); a negative value advances it (each
        sample takes the value from ``abs(shift)`` samples later, leaving
        the last ``abs(shift)`` samples as NaN). Applied after
        `remove_holds` and before `offset`. Optional; defaults to
        ``None``, meaning no shift is applied.
    offset : float or None
        A fixed offset to add to this channel's data, e.g. to correct a
        known calibration bias. Applied after `remove_holds`/`shift`.
        Optional; defaults to ``None``, meaning no offset is applied.
    """

    model_config = ConfigDict(extra="forbid")

    remove_holds: bool = True
    shift: int | None = None
    offset: float | None = None


class ProfileSettings(BaseModel):
    """Settings for identifying individual profiles (casts) via `profinder`.

    Fields mirror `profinder.find_profiles`'s parameters, flattened into
    named, documented settings rather than passing through opaque `dict`
    kwargs. See `ctd_processing.process.profiles.find_profiles`, which
    applies these to the dataset's `sea_pressure` channel, and
    `ctd_processing.process.profiles.resolve_cast_slices`, which uses
    `direction` (not `speed_threshold_direction`) to decide which cast(s)
    of each identified turnaround are actually written out as profiles.

    Attributes
    ----------
    apply_smoothing : bool
        Whether to apply Savitzky-Golay smoothing to the pressure record
        before detecting profiles. Defaults to ``False``.
    window_length : int
        Savitzky-Golay window length, in samples. Only used if
        `apply_smoothing` is ``True``. Defaults to ``9``.
    polyorder : int
        Savitzky-Golay polynomial order. Only used if `apply_smoothing`
        is ``True``. Defaults to ``2``.
    min_pressure : float
        A profile must start and end at a sea pressure greater than this
        value, in dbar, to be considered a real, in-water profile.
        Defaults to ``-1.0``.
    peak_height : float
        Minimum sea pressure, in dbar, for a cast turnaround (maximum
        pressure) to be detected as a peak. Forwarded to
        `scipy.signal.find_peaks` as its ``height`` argument. Defaults to
        ``25.0``.
    peak_distance : int
        Minimum number of samples between detected cast turnarounds.
        Forwarded to `scipy.signal.find_peaks` as its ``distance``
        argument. Defaults to ``200``.
    peak_width : int
        Minimum width, in samples, of a detected cast turnaround.
        Forwarded to `scipy.signal.find_peaks` as its ``width`` argument.
        Defaults to ``200``.
    peak_prominence : float
        Minimum prominence, in dbar, of a detected cast turnaround.
        Forwarded to `scipy.signal.find_peaks` as its ``prominence``
        argument. Defaults to ``25.0``.
    trough_prominence : float
        Minimum prominence, in dbar, of a detected surface point (i.e. a
        trough in sea pressure). Forwarded to `scipy.signal.find_peaks`
        as its ``prominence`` argument. Defaults to ``2.0``.
    trough_distance : int
        Minimum number of samples between detected surface points.
        Forwarded to `scipy.signal.find_peaks` as its ``distance``
        argument. Defaults to ``5``.
    trough_width : int
        Minimum width, in samples, of a detected surface point.
        Forwarded to `scipy.signal.find_peaks` as its ``width`` argument.
        Defaults to ``5``.
    run_length : int
        Number of consecutive samples of consistent pressure change
        required to confirm a real descent/ascent, guarding against
        noise. Defaults to ``4``.
    min_pressure_change : float
        Minimum pressure change, in dbar, between consecutive samples
        for `run_length`'s consistency check. Defaults to ``0.01``.
    apply_speed_threshold : bool
        Whether to additionally require a minimum profiling speed
        (computed from sea pressure and time), rather than relying only
        on peak/trough detection. Defaults to ``False``.
    min_speed : float
        Minimum profiling speed, in dbar/s, required when
        `apply_speed_threshold` is ``True``. Defaults to ``0.2``.
    speed_threshold_direction : {"up", "down", "both"}
        Forwarded to `profinder.find_profiles`'s own ``direction``
        argument. Only relevant when `apply_speed_threshold` is
        ``True``: `profinder` always identifies both the downcast and
        upcast of every turnaround regardless of this setting, but only
        refines the boundary of the segment(s) named here using the
        `min_speed` check -- the other segment keeps its unrefined
        peak/trough boundary. Independent of `direction` below, which
        controls which cast(s) are written out as separate profiles, not
        which are identified or speed-refined. Defaults to ``"both"``.
    direction : {"up", "down", "both"}
        Which cast direction(s) to write out as separate profiles (see
        `ctd_processing.process.profiles.resolve_cast_slices`).
        ``"down"``/``"up"`` extracts only the downcast/upcast segment of
        each identified turnaround; ``"both"`` extracts the downcast and
        upcast as two separate profiles. In every case, the dwell between
        a turnaround's ``down_end`` and ``up_start`` (e.g. time spent at
        the bottom of a cast) is never included in an extracted profile.
        Defaults to ``"down"``.
    missing : {"raise", "drop"}
        How to handle non-finite values in the pressure record:
        ``"raise"`` raises an error, ``"drop"`` drops them before
        detection. Defaults to ``"drop"``, not `profinder`'s own
        ``"raise"`` default -- `sea_pressure` routinely has NaNs from
        upstream `remove_holds` processing (see
        `RawChannelSettings.remove_holds`), so treating that as an
        error would be routine pipeline behavior rejecting itself.
    """

    model_config = ConfigDict(extra="forbid")

    apply_smoothing: bool = False
    window_length: int = 9
    polyorder: int = 2
    min_pressure: float = -1.0
    peak_height: float = 25.0
    peak_distance: int = 200
    peak_width: int = 200
    peak_prominence: float = 25.0
    trough_prominence: float = 2.0
    trough_distance: int = 5
    trough_width: int = 5
    run_length: int = 4
    min_pressure_change: float = 0.01
    apply_speed_threshold: bool = False
    min_speed: float = 0.2
    speed_threshold_direction: Literal["up", "down", "both"] = "both"
    direction: Literal["up", "down", "both"] = "down"
    missing: Literal["raise", "drop"] = "drop"


class CTLagSettings(BaseModel):
    """Settings for the conductivity/temperature (CT) lag correction.

    See `ctd_processing.process.ct_lag`, which applies these to a
    dataset's `electrical_conductivity`, `temperature`,
    and `sea_pressure` channels once profiles have been identified (see
    `ProfileSettings`). Conductivity and temperature sensors respond at
    slightly different speeds, so the two channels sample the same water
    parcel at slightly different times; shifting conductivity by a small
    number of samples relative to temperature reduces the resulting
    salinity spiking. This computes a single shift for the whole
    deployment, not one per profile.

    Attributes
    ----------
    enabled : bool
        Whether to compute and apply this correction. Defaults to
        ``False``. To apply a known, fixed shift instead of computing one
        here, set `RawChannelSettings.shift` on the
        `electrical_conductivity` channel directly rather than
        enabling this -- there is no manual-value option here.
    sea_pressure_min : float or None
        If set, only samples with `sea_pressure` greater than or equal to
        this value (in dbar) feed the lag search. Optional; defaults to
        ``None``, meaning no lower bound. Useful for excluding unreliable
        near-surface measurements or sections with highly variable
        profiling speed.
    sea_pressure_max : float or None
        If set, only samples with `sea_pressure` less than or equal to
        this value (in dbar) feed the lag search. Optional; defaults to
        ``None``, meaning no upper bound.
    window_length : int
        Width, in samples, of the running-mean high-pass filter used to
        isolate salinity spiking when scoring a candidate lag. Must be
        odd. Defaults to ``21``.
    min_lag : int
        Smallest candidate lag, in samples, to search over. Defaults to
        ``-20``.
    max_lag : int
        Largest candidate lag, in samples, to search over. Defaults to
        ``20``. Must be greater than or equal to `min_lag`.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    sea_pressure_min: float | None = None
    sea_pressure_max: float | None = None
    window_length: int = 21
    min_lag: int = -20
    max_lag: int = 20

    @model_validator(mode="after")
    def _validate_search_range(self) -> "CTLagSettings":
        """Require an odd `window_length` and `min_lag` <= `max_lag`."""
        if self.window_length % 2 == 0:
            raise ValueError(
                f"window_length must be odd; got {self.window_length}."
            )
        if self.min_lag > self.max_lag:
            raise ValueError(
                f"min_lag ({self.min_lag}) must be <= max_lag ({self.max_lag})."
            )
        return self


class GeolocationSettings(BaseModel):
    """Settings for attaching a position to each extracted profile.

    See `ctd_processing.process.geolocation.attach_geolocation`, applied to
    each profile's own extracted `Dataset` after it is sliced out of the
    full deployment (see
    `ctd_processing.process.geolocation.attach_geolocation_to_profiles`).
    Every profile is given a `profile_start_time`/`profile_end_time` (its
    first/last `time` samples) and a `latitude`/`longitude` position,
    recorded in that profile's `Dataset.metadata`. This step is not
    optional -- exactly one of `external_dataset_path` or
    `reference_latitude`/`reference_longitude` must be configured; there is
    no numeric fallback, so an unconfigured project fails validation rather
    than silently attaching a placeholder position.

    Attributes
    ----------
    external_dataset_path : pathlib.Path or None
        Path to a netCDF file holding a `latitude_variable`/
        `longitude_variable` time series to interpolate each profile's
        position from, evaluated at the profile's start time (its
        "canonical" time). `latitude_variable`/`longitude_variable` must
        share their dimension with `time_variable`. Resolved the same way
        as `ctd_processing.config.PathsSettings.rsk_directory` when
        relative. Optional; defaults to ``None``. Mutually exclusive with
        `reference_latitude`/`reference_longitude`.
    latitude_variable : str
        Name of the latitude variable in `external_dataset_path`, in
        decimal degrees north. Defaults to ``"latitude"``.
    longitude_variable : str
        Name of the longitude variable in `external_dataset_path`, in
        decimal degrees east. Defaults to ``"longitude"``.
    time_variable : str
        Name of the time coordinate in `external_dataset_path` that
        `latitude_variable`/`longitude_variable` are indexed by. Defaults
        to ``"time"``.
    reference_latitude : float or None
        A fixed latitude, in decimal degrees north (``-90`` to ``90``),
        used for every profile instead of interpolating from an external
        dataset. Optional; defaults to ``None``. Mutually exclusive with
        `external_dataset_path`; must be set together with
        `reference_longitude`.
    reference_longitude : float or None
        A fixed longitude, in decimal degrees east (``-180`` to ``180``),
        used for every profile instead of interpolating from an external
        dataset. Optional; defaults to ``None``. Mutually exclusive with
        `external_dataset_path`; must be set together with
        `reference_latitude`.

    Raises
    ------
    ValueError
        If both `external_dataset_path` and a reference position are set,
        if only one of `reference_latitude`/`reference_longitude` is set,
        or if neither an external dataset nor a complete reference
        position is set.
    """

    model_config = ConfigDict(extra="forbid")

    external_dataset_path: Path | None = None
    latitude_variable: str = "latitude"
    longitude_variable: str = "longitude"
    time_variable: str = "time"
    reference_latitude: float | None = Field(default=None, ge=-90.0, le=90.0)
    reference_longitude: float | None = Field(default=None, ge=-180.0, le=180.0)

    @model_validator(mode="after")
    def _validate_exactly_one_source(self) -> "GeolocationSettings":
        """Require exactly one geolocation source to be configured."""
        has_external = self.external_dataset_path is not None
        has_lat = self.reference_latitude is not None
        has_lon = self.reference_longitude is not None
        if has_external and (has_lat or has_lon):
            raise ValueError(
                "Set either external_dataset_path or "
                "reference_latitude/reference_longitude, not both."
            )
        if has_lat != has_lon:
            raise ValueError(
                "reference_latitude and reference_longitude must be set "
                "together."
            )
        if not has_external and not has_lat:
            raise ValueError(
                "Set either external_dataset_path or "
                "reference_latitude/reference_longitude."
            )
        return self


class DerivedVariablesSettings(BaseModel):
    """Settings for TEOS-10 derived variables computed via `gsw`.

    Each enabled field selects one derived variable from
    `ctd_processing.variables.catalog` (see `DERIVED_OUTPUT_FLAGS`), which
    `ctd_processing.process.derived_variables.compute_variables` computes
    for every profile after a position has been attached to each of them
    (see `GeolocationSettings`) and before they are written out (see
    `ctd_processing.process.process_deployment`).

    Only what the enabled fields need is computed: an intermediate such as
    practical salinity is computed (and despiked, if configured) only when
    an enabled output depends on it, and is written out only when its own
    field is enabled. Likewise, an input channel (e.g.
    `electrical_conductivity`) or the profile's position is only required
    by the fields that use it. Disabling every field skips derived
    variables entirely.

    `dissolved_oxygen_concentration` and `dissolved_oxygen_saturation` are
    read-or-derive variables (see
    `ctd_processing.variables.model.MaybeRawVariable`): each is read from
    the ``.rsk`` file only when declared raw (it has a
    `ProcessSettings.raw_channels` entry), derived only when its field
    here is enabled, and otherwise skipped. Declaring one both raw and
    derived is an error, as is enabling an output whose inputs are
    neither read nor derived (see `resolve_variable_settings`).

    Attributes
    ----------
    z : bool
        Whether to compute height, in meters (`gsw.z_from_p`; negative in
        the ocean), added under the channel key ``"z"``. Defaults to
        ``True``.
    practical_salinity : bool
        Whether to compute practical salinity (`gsw.SP_from_C`), added
        under ``"practical_salinity"``. Computed from the corrected
        measured channels; an instrument's own onboard salinity is never
        read. Defaults to ``True``.
    absolute_salinity : bool
        Whether to compute absolute salinity (`gsw.SA_from_SP`), added
        under ``"absolute_salinity"``. Defaults to ``True``.
    conservative_temperature : bool
        Whether to compute conservative temperature (`gsw.CT_from_t`),
        added under ``"conservative_temperature"``. Defaults to ``True``.
    potential_density : bool
        Whether to compute potential density anomaly referenced to 0 dbar
        (`gsw.sigma0`), added under ``"density_anomaly"``. Defaults to
        ``True``.
    potential_temperature : bool
        Whether to compute potential temperature referenced to 0 dbar
        (`gsw.pt0_from_t`), added under ``"potential_temperature"``.
        Defaults to ``False``.
    sound_speed : bool
        Whether to compute the speed of sound in sea water
        (`gsw.sound_speed`), added under ``"speed_of_sound"``. Defaults
        to ``False``.
    density : bool
        Whether to compute in-situ density (`gsw.rho`), added under
        ``"sea_water_density"``. Defaults to ``False``.
    spiciness : bool
        Whether to compute spiciness referenced to 0 dbar
        (`gsw.spiciness0`), added under ``"spiciness"``. No CF standard
        name exists for this quantity. Defaults to ``False``.
    freezing_point : bool
        Whether to compute the Conservative Temperature at which seawater
        freezes (`gsw.CT_freezing`, with ``saturation_fraction=0`` --
        dissolved-air effects on the freezing point are not modeled),
        added under ``"freezing_point"``. No CF standard name exists for
        this quantity. Defaults to ``False``.
    thermal_expansion : bool
        Whether to compute the thermal expansion coefficient
        (`gsw.alpha`), added under ``"thermal_expansion_coefficient"``.
        No CF standard name exists for this quantity. Defaults to
        ``False``.
    haline_contraction : bool
        Whether to compute the haline contraction coefficient
        (`gsw.beta`), added under ``"haline_contraction_coefficient"``.
        No CF standard name exists for this quantity. Defaults to
        ``False``.
    dissolved_oxygen_concentration : bool
        Whether to derive dissolved oxygen concentration, in umol/L, from
        the measured ``dissolved_oxygen_saturation`` and the oxygen
        solubility at 100% air-sea equilibrium (`gsw.O2sol`), added under
        ``"dissolved_oxygen_concentration"``. Requires
        ``dissolved_oxygen_saturation`` to be declared raw. Defaults to
        ``False``.
    dissolved_oxygen_saturation : bool
        Whether to derive dissolved oxygen saturation, in percent, from
        the measured ``dissolved_oxygen_concentration``, added under
        ``"dissolved_oxygen_saturation"``. Requires
        ``dissolved_oxygen_concentration`` to be declared raw. Defaults to
        ``False``.
    oxygen_per_unit_mass : bool
        Whether to compute dissolved oxygen per unit mass, in umol/kg,
        from ``dissolved_oxygen_concentration`` (read or derived), added
        under ``"oxygen_per_unit_mass"``. Defaults to ``False``.
    """

    model_config = ConfigDict(extra="forbid")

    z: bool = True
    practical_salinity: bool = True
    absolute_salinity: bool = True
    conservative_temperature: bool = True
    potential_density: bool = True
    potential_temperature: bool = False
    sound_speed: bool = False
    density: bool = False
    spiciness: bool = False
    freezing_point: bool = False
    thermal_expansion: bool = False
    haline_contraction: bool = False
    dissolved_oxygen_concentration: bool = False
    dissolved_oxygen_saturation: bool = False
    oxygen_per_unit_mass: bool = False


RejectionMethod = Literal[
    "gpd_percentile", "raw_percentile", "absolute_threshold"
]


class DespikeChannelOverride(BaseModel):
    """One channel's override of the project-wide `DespikeSettings`.

    The value of `ChannelSettings.despiking` (a
    ``[process.channels.<name>.despiking]`` table), kept as a separate
    key from `ChannelSettings.despike` (the plain enable/disable
    ``bool``) so the two can't collide as a single TOML key that's
    sometimes a scalar and sometimes a table. See `ChannelSettings.despike`
    for how this combines with the project-wide defaults, and for
    despike timing.

    Attributes
    ----------
    reference_window_length : int or None
        Override of the project-wide
        `DespikeSettings.reference_window_length` for this channel. Not
        validated here -- an even value only fails once merged and
        resolved (see `resolve_variable_settings`). Optional; defaults to
        ``None``, meaning inherit.
    fit_percentile : float or None
        Override of the project-wide `DespikeSettings.fit_percentile` for
        this channel. Optional; defaults to ``None``, meaning inherit.
    rejection_percentile : float or None
        Override of the project-wide `DespikeSettings.rejection_percentile`
        for this channel. Optional; defaults to ``None``, meaning inherit.
    min_exceedances : int or None
        Override of the project-wide `DespikeSettings.min_exceedances` for
        this channel. Optional; defaults to ``None``, meaning inherit.
    rejection_method : RejectionMethod or None
        Override of the project-wide `DespikeSettings.rejection_method`
        for this channel. Optional; defaults to ``None``, meaning inherit.
    rejection_threshold : float or None
        Override of the project-wide `DespikeSettings.rejection_threshold`
        for this channel. Not validated here -- required-together with
        `rejection_method` only once merged and resolved (see
        `resolve_variable_settings`). Optional; defaults to ``None``,
        meaning inherit.
    """

    model_config = ConfigDict(extra="forbid")

    reference_window_length: int | None = None
    fit_percentile: float | None = None
    rejection_percentile: float | None = None
    min_exceedances: int | None = None
    rejection_method: RejectionMethod | None = None
    rejection_threshold: float | None = None


class DespikeSettings(BaseModel):
    """Project-wide default settings for despiking with a rolling median.

    See `ctd_processing.process.despike` and
    `ctd_processing.config.resolve_variable_settings`. A channel is
    smoothed with a rolling median filter of `reference_window_length` to
    get a "reference" series; points whose residual against that
    reference exceeds a rejection threshold are replaced with NaN, in a
    single detect-and-replace pass (no repeat/iterate option -- see
    `rejection_method` for why). How that threshold is resolved is
    controlled by `rejection_method`.

    These are project-wide defaults only; whether a given channel is
    despiked at all, and any per-channel overrides of these values, are
    configured on that channel's `ChannelSettings.despike`/`despiking`
    (see `ProcessSettings.channels`).

    Attributes
    ----------
    reference_window_length : int
        Width, in samples, of the rolling median filter used for the
        "reference" series. Must be odd. Defaults to ``31`` -- a robust
        reference needs on the order of 30 samples in its window before it
        reliably rejects an isolated spike rather than being dragged by
        it, wider than `pyrsktools.RSK.despike`'s own default of ``3``.
    fit_percentile : float
        Only used when `rejection_method` is ``"gpd_percentile"``.
        Percentile of ``|residual|`` used as the peaks-over-threshold
        fitting threshold ``u`` -- the point above which the tail is
        assumed to follow a Generalized Pareto Distribution (GPD) closely
        enough to fit, not the final rejection cutoff itself. Defaults to
        ``90.0``; rarely needs changing.
    rejection_percentile : float
        The percentile of ``|residual|`` the resolved rejection threshold
        corresponds to. Under `rejection_method` ``"gpd_percentile"``,
        this is extrapolated from the fitted GPD tail beyond
        `fit_percentile`; under ``"raw_percentile"``, it's a plain
        empirical percentile of the data with no extrapolation. Unused
        under ``"absolute_threshold"``. Defaults to ``99.9`` -- validated
        (across 8+ real deployments, clustering consecutive flagged
        samples into "events") to consistently land at a small,
        single-digit count of genuine spike-like events per cast,
        regardless of deployment size or tail heaviness.
    min_exceedances : int
        Only used when `rejection_method` is ``"gpd_percentile"``.
        Minimum number of points exceeding the `fit_percentile` threshold
        required to trust the GPD fit; below this, falls back to a plain
        empirical `rejection_percentile` (no extrapolation) instead of
        fitting shape/scale parameters on too few points. Defaults to
        ``200``, a starting point rather than a rigorously tuned value.
    rejection_method : RejectionMethod
        How the rejection threshold is resolved. ``"gpd_percentile"``
        (the default): fit a Generalized Pareto Distribution to
        ``|residual|``'s tail via peaks-over-threshold (justified by the
        Pickands-Balkema-de Haan theorem, which holds regardless of the
        residual's actual distribution) and extrapolate to
        `rejection_percentile`, falling back to a plain percentile per
        `min_exceedances`. ``"raw_percentile"``: skip the GPD fit
        entirely and use
        ``numpy.percentile(abs(residual), rejection_percentile)``
        directly, with no tail extrapolation. ``"absolute_threshold"``:
        skip computing anything from the data and use
        `rejection_threshold` verbatim, in the channel's own units. The
        latter two exist for users manually tuning despiking who want to
        avoid the cost/opacity of a GPD fit -- the GPD fit is meant to
        provide a reliable default, not to be mandatory.
    rejection_threshold : float or None
        The rejection threshold to use verbatim when `rejection_method`
        is ``"absolute_threshold"``. Required in that case; must be left
        unset (``None``, the default) for every other `rejection_method`.
    """

    model_config = ConfigDict(extra="forbid")

    reference_window_length: int = 31
    fit_percentile: float = 90.0
    rejection_percentile: float = 99.9
    min_exceedances: int = 200
    rejection_method: RejectionMethod = "gpd_percentile"
    rejection_threshold: float | None = None

    @model_validator(mode="after")
    def _validate_window_length(self) -> "DespikeSettings":
        """Require an odd `reference_window_length`."""
        if self.reference_window_length % 2 == 0:
            raise ValueError(
                "reference_window_length must be odd; got "
                f"{self.reference_window_length}."
            )
        return self

    @model_validator(mode="after")
    def _validate_percentiles(self) -> "DespikeSettings":
        """Require `0 < fit_percentile < rejection_percentile < 100`."""
        if not (0 < self.fit_percentile < self.rejection_percentile < 100):
            raise ValueError(
                "Require 0 < fit_percentile < rejection_percentile < 100; "
                f"got fit_percentile={self.fit_percentile}, "
                f"rejection_percentile={self.rejection_percentile}."
            )
        if self.min_exceedances <= 0:
            raise ValueError(
                f"min_exceedances must be positive; got {self.min_exceedances}."
            )
        return self

    @model_validator(mode="after")
    def _validate_rejection_threshold(self) -> "DespikeSettings":
        """Require `rejection_threshold` iff `rejection_method` needs it."""
        needs_threshold = self.rejection_method == "absolute_threshold"
        has_threshold = self.rejection_threshold is not None
        if needs_threshold and not has_threshold:
            raise ValueError(
                "rejection_threshold is required when rejection_method is "
                "'absolute_threshold'."
            )
        if has_threshold and not needs_threshold:
            raise ValueError(
                "rejection_threshold must be left unset unless "
                f"rejection_method is 'absolute_threshold'; got "
                f"rejection_method={self.rejection_method!r}."
            )
        return self


class ChannelSettings(BaseModel):
    """Per-channel output settings: despiking and output precision.

    An entry in `ProcessSettings.channels`, keyed by the catalog name of
    a raw variable (e.g. ``"temperature"``) or a derived variable (e.g.
    ``"practical_salinity"``) -- see `ctd_processing.variables.catalog`.
    A channel with no entry here uses every default below.

    Attributes
    ----------
    despike : bool
        Whether to despike this channel. ``False`` (the default): not
        despiked. ``True``: despiked using the project-wide
        `ProcessSettings.despiking` defaults, as overridden by
        `despiking` below (see `resolve_variable_settings`). Despiking
        runs as soon as a channel exists -- for raw channels, before any
        derived variable is computed from them; for derived channels,
        immediately after that quantity is computed and before it feeds
        the next one (e.g. `practical_salinity` is despiked before it's
        used to compute `absolute_salinity`). A derived variable that
        nothing enabled depends on is never computed, so never despiked.
    despiking : DespikeChannelOverride
        This channel's overrides of the project-wide
        `ProcessSettings.despiking` defaults' `threshold`/
        `reference_window_length`/`scale_window_length`/`iterations` (a
        ``[process.channels.<name>.despiking]`` table). Only takes
        effect when `despike` is ``True`` -- a channel with `despike`
        left at ``False`` is not despiked regardless of what's set here.
        Optional; every field defaults to ``None``, meaning inherit the
        project-wide default.
    output_dtype : str or None
        The numpy floating-point dtype (e.g. ``"float32"``,
        ``"float64"``) this channel's data is cast to when written.
        Optional; defaults to ``None``, meaning use
        `ProcessSettings.output_dtype`, the project-wide default. See
        `VariableSettings.output_dtype`.
    """

    model_config = ConfigDict(extra="forbid")

    despike: bool = False
    despiking: DespikeChannelOverride = Field(
        default_factory=DespikeChannelOverride
    )
    output_dtype: str | None = None

    @field_validator("output_dtype")
    @classmethod
    def _validate_output_dtype(cls, value: str | None) -> str | None:
        """Require `output_dtype`, if set, to be a floating numpy dtype."""
        if value is not None:
            _check_output_dtype(value)
        return value


class NetcdfCompressionSettings(BaseModel):
    """Zlib compression settings applied to floating-point netCDF variables.

    Shared, one source of truth, by `ProcessSettings.netcdf_compression`
    (profile-level netCDF; see
    `ctd_processing.process.save_netcdf.write_netcdf`) and
    `BinSettings.netcdf_compression` (deployment-level binned netCDF; see
    `ctd_processing.bin.save.save_binned_dataset`) -- both write via
    xarray + h5netcdf, so both compress the same way, via
    `ctd_processing.process.save_netcdf.netcdf_compression_encoding`. Only
    ever applies to floating-point data variables; every coordinate
    (``time``, and for binned files also the binning channel etc.) is
    always left uncompressed regardless of these settings -- a monotonic
    timestamp array compresses poorly and isn't worth the encoding
    complexity.

    Attributes
    ----------
    enabled : bool
        Whether to compress floating-point variables at all. Defaults to
        ``True``, matching this package's previous hardcoded behavior.
        ``False`` writes fully uncompressed netCDF files.
    complevel : int
        Zlib compression level passed to h5netcdf, ``0`` (fastest, no
        compression) to ``9`` (slowest, most compression). Only takes
        effect when `enabled` is ``True``. Defaults to ``4``, this
        package's previous hardcoded value.
    shuffle : bool
        Whether to apply HDF5's shuffle filter before compressing (groups
        like-significance bytes across values -- typically improves
        compression for floats at negligible cost). Only takes effect
        when `enabled` is ``True``. Defaults to ``True``, this package's
        previous hardcoded value.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    complevel: int = Field(default=4, ge=0, le=9)
    shuffle: bool = True


class ParquetCompressionSettings(BaseModel):
    """zstd compression settings for profile Parquet output.

    See `ctd_processing.process.save_parquet.write_parquet`. Byte-stream-
    split encoding for floating-point columns is unaffected by `enabled`
    -- it is a column-encoding transform, independent of the zstd codec
    choice, not a second compression algorithm.

    Attributes
    ----------
    enabled : bool
        Whether to zstd-compress at all. Defaults to ``True``, matching
        this package's previous hardcoded behavior. ``False`` writes
        with ``compression="none"``.
    level : int or None
        zstd compression level, ``1`` (fastest, least compression) to
        ``22`` (slowest, most compression). Only takes effect when
        `enabled` is ``True``. Defaults to ``None``, meaning pyarrow's/
        zstd's own default level -- matching this package's previous
        behavior, which never set a level explicitly.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    level: int | None = Field(default=None, ge=1, le=22)


class ZarrCompressionSettings(BaseModel):
    """Blosc compression settings for the binned Zarr store.

    See `ctd_processing.bin.save.save_binned_dataset`, which applies
    these to every floating-point data variable via
    `zarr.codecs.BloscCodec`; every coordinate is always left
    uncompressed, matching `NetcdfCompressionSettings`'s treatment of
    ``time``. There is no previous hardcoded behavior to preserve here --
    `save_binned_dataset` previously wrote Zarr with no explicit
    compressor at all, silently inheriting whatever zarr's own library
    default happened to be (as of zarr 3.3.0, an unconfigured, un-shuffled
    ``ZstdCodec(level=0)``). These settings replace that accidental
    default with an explicit, deliberately chosen one.

    Attributes
    ----------
    enabled : bool
        Whether to compress floating-point variables at all. Defaults to
        ``True``. ``False`` writes with an explicit empty ``compressors``
        list (zarr's raw ``BytesCodec`` only).
    cname : {"blosclz", "lz4", "lz4hc", "snappy", "zlib", "zstd"}
        The Blosc-internal codec. Only takes effect when `enabled` is
        ``True``. Defaults to ``"zstd"``.
    clevel : int
        Blosc compression level, ``0`` (fastest, no compression) to ``9``
        (slowest, most compression). Only takes effect when `enabled` is
        ``True``. Defaults to ``5``, Blosc's own conventional default.
    shuffle : {"noshuffle", "shuffle", "bitshuffle"} or None
        Byte-shuffle filter applied before compressing. Only takes effect
        when `enabled` is ``True``. Defaults to ``None``, meaning
        `zarr.codecs.BloscCodec` picks automatically based on each
        variable's dtype.
    """

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    cname: Literal["blosclz", "lz4", "lz4hc", "snappy", "zlib", "zstd"] = "zstd"
    clevel: int = Field(default=5, ge=0, le=9)
    shuffle: Literal["noshuffle", "shuffle", "bitshuffle"] | None = None


class ProcessSettings(BaseModel):
    """Settings specific to the ``process`` command.

    Attributes
    ----------
    read_channels : list[str]
        Restrict which raw variables are read from the deployment's
        ``.rsk`` file to exactly these catalog names (e.g.
        ``"temperature"``, ``"electrical_conductivity"`` -- see
        `ctd_processing.variables.catalog`). Applied while building the
        `Dataset` (see `ctd_processing.process.build.build_dataset`),
        before any other processing step, so a variable excluded here is
        never read into memory at all. Naming anything that is not a
        catalogued raw variable or a read-or-derive variable declared raw
        (see `raw_channels`), or a variable the deployment did not
        record, is an error. Defaults to an empty list, meaning every
        catalogued raw variable present in the file is read.
    start_time : datetime.datetime or None
        If set, only samples at or after this time are read from the
        ``.rsk`` file -- applied via `pyrsktools.RSK.readdata`'s ``t1``
        directly, so an excluded sample is never read into memory at
        all. A naive (timezone-unaware) value is assumed to already be
        the instrument's own clock (RBR logs in UTC); a timezone-aware
        value is converted to naive UTC. Optional; defaults to ``None``,
        meaning no lower bound. Set project-wide (``[process]``) to bound
        an entire cruise, or per deployment
        (``[deployments.<stem>.process]``) to exclude one specific
        ``.rsk`` file's leftover data from a previous deployment that
        wasn't wiped before the instrument was redeployed and recorded
        over it -- the deployment override is keyed by filename stem, so
        it targets exactly the file with the problem.
    end_time : datetime.datetime or None
        As `start_time`, but an upper bound: only samples at or before
        this time are read. Optional; defaults to ``None``, meaning no
        upper bound. Must be strictly after `start_time` if both are set.
    raw_channels : dict[str, RawChannelSettings]
        Per-raw-variable processing settings, keyed by the raw variable's
        catalog name (e.g. ``"temperature"`` -- see
        `ctd_processing.variables.catalog`). A raw variable needs no
        entry here at all; an absent entry just means
        `RawChannelSettings`'s defaults apply to it. A read-or-derive
        variable (e.g. ``"dissolved_oxygen_saturation"``) is different:
        it is read only if it has an entry here -- an empty table is
        enough -- and otherwise skipped or derived (see
        `DerivedVariablesSettings`). A key that is not a catalogued raw or
        read-or-derive variable is ignored with a warning (see
        `resolve_variable_settings`). Defaults to an empty dict.
    atmospheric_pressure : float
        Constant atmospheric pressure, in dbar, subtracted from the
        `absolute_pressure` channel to compute `sea_pressure` (see
        `ctd_processing.variables.catalog.SEA_PRESSURE`). A
        `sea_pressure` channel stored in the ``.rsk`` file by RBR's
        Ruskin software is never read: it is a derived quantity, so it is
        always recomputed here from the measured `absolute_pressure`. The
        value used is recorded in every output file's metadata. Defaults
        to ``10.1325`` (one standard atmosphere).
    profiles : ProfileSettings
        Settings for identifying individual profiles from `sea_pressure`
        (see `ProfileSettings`). Optional; every field has a default.
    ct_lag : CTLagSettings
        Settings for the conductivity/temperature lag correction (see
        `CTLagSettings`), applied after `profiles` are identified.
        Optional; every field has a default, and `CTLagSettings.enabled`
        defaults to ``False``.
    profile_format : {"netcdf", "parquet"}
        File format for extracted profile files written to
        ``paths.profiles_directory`` (see
        `ctd_processing.process.save.save_profile`). ``"parquet"``
        (the default) is written per `parquet_compression`, with
        byte-stream-split encoding for float columns -- the better fit
        for this fast, size-sensitive intermediate stage. ``"netcdf"``
        writes CF-compliant files (``units``/``long_name``/
        ``standard_name`` as variable attributes, project/deployment
        metadata and processing history as global attributes) via
        `xarray` and `h5netcdf`, compressed per `netcdf_compression` --
        better for long-term self-description and interop with CF-aware
        tools (e.g. ERDDAP, OceanSITES). Defaults to ``"parquet"``.
    netcdf_compression : NetcdfCompressionSettings
        Compression settings applied when `profile_format` is
        ``"netcdf"`` (see `NetcdfCompressionSettings`). Optional; every
        field has a default. Ignored when `profile_format` is
        ``"parquet"``.
    parquet_compression : ParquetCompressionSettings
        Compression settings applied when `profile_format` is
        ``"parquet"`` (see `ParquetCompressionSettings`). Optional;
        every field has a default. Ignored when `profile_format` is
        ``"netcdf"``.
    geolocation : GeolocationSettings
        Settings for attaching a position to each extracted profile (see
        `GeolocationSettings`). Required -- unlike every other field of
        this class, it has no default, since `GeolocationSettings` itself
        has no valid unconfigured state.
    derived_variables : DerivedVariablesSettings
        Settings for TEOS-10 derived variables computed via `gsw` (see
        `DerivedVariablesSettings`), applied to each profile right after
        `geolocation` and before it is written out. Optional; every field
        has a default.
    despiking : DespikeSettings
        Project-wide default despike settings (see `DespikeSettings`).
        Whether a given channel is actually despiked, and any per-channel
        overrides of these defaults, are configured on that channel's
        entry in `channels` instead. Optional; every field has a default.
    channels : dict[str, ChannelSettings]
        Per-channel output settings -- despiking and `output_dtype` --
        keyed by catalog name, raw or derived (see `ChannelSettings`). A
        channel needs no entry here at all; an absent entry just means
        `ChannelSettings`'s defaults apply to it (not despiked, written
        in `output_dtype`). A key that is not a catalogued raw or derived
        variable is ignored with a warning (see
        `resolve_variable_settings`). Defaults to an empty dict.
    output_dtype : str
        Project-wide default numpy floating-point dtype (e.g.
        ``"float32"``, ``"float64"``) every channel is cast to when
        written, unless overridden by that channel's own
        `ChannelSettings.output_dtype` (see `VariableSettings.output_dtype`).
        Defaults to ``"float32"``.
    """

    model_config = ConfigDict(extra="forbid")

    read_channels: list[str] = Field(default_factory=list)
    start_time: datetime.datetime | None = None
    end_time: datetime.datetime | None = None
    raw_channels: dict[str, RawChannelSettings] = Field(default_factory=dict)
    atmospheric_pressure: float = 10.1325
    profiles: ProfileSettings = Field(default_factory=ProfileSettings)
    ct_lag: CTLagSettings = Field(default_factory=CTLagSettings)
    profile_format: Literal["netcdf", "parquet"] = "parquet"
    netcdf_compression: NetcdfCompressionSettings = Field(
        default_factory=NetcdfCompressionSettings
    )
    parquet_compression: ParquetCompressionSettings = Field(
        default_factory=ParquetCompressionSettings
    )
    geolocation: GeolocationSettings
    derived_variables: DerivedVariablesSettings = Field(
        default_factory=DerivedVariablesSettings
    )
    despiking: DespikeSettings = Field(default_factory=DespikeSettings)
    channels: dict[str, ChannelSettings] = Field(default_factory=dict)
    output_dtype: str = "float32"

    @field_validator("output_dtype")
    @classmethod
    def _validate_output_dtype(cls, value: str) -> str:
        """Require `output_dtype` to be a floating numpy dtype."""
        _check_output_dtype(value)
        return value

    @field_validator("start_time", "end_time")
    @classmethod
    def _normalize_to_naive_utc(
        cls, value: datetime.datetime | None
    ) -> datetime.datetime | None:
        """Convert a timezone-aware datetime to naive UTC; leave naive as-is."""
        if value is not None and value.tzinfo is not None:
            value = value.astimezone(datetime.UTC).replace(tzinfo=None)
        return value

    @model_validator(mode="after")
    def _validate_time_range(self) -> "ProcessSettings":
        """Require `start_time` to be strictly before `end_time`."""
        if (
            self.start_time is not None
            and self.end_time is not None
            and self.start_time >= self.end_time
        ):
            raise ValueError(
                f"start_time ({self.start_time}) must be before end_time "
                f"({self.end_time})."
            )
        return self


BinMethod = Literal[
    "mean", "median", "trimmed_mean", "winsorized_mean", "huber", "biweight"
]


class TrimmedMeanSettings(BaseModel):
    """Settings for the ``trimmed_mean`` bin-averaging method.

    See `ctd_processing.bin.robust.trimmed_mean`.

    Attributes
    ----------
    proportion_to_cut : float
        Fraction of points dropped from each tail (by rank) before
        averaging the rest. Must be in ``[0, 0.5)``. Defaults to ``0.2``
        (20% from each end).
    """

    model_config = ConfigDict(extra="forbid")

    proportion_to_cut: float = Field(default=0.2, ge=0.0, lt=0.5)


class TrimmedMeanOverride(BaseModel):
    """One channel's override of the project-wide `TrimmedMeanSettings`.

    See `BinChannelSettings.trimmed_mean` and `resolve_bin_variable_settings`.

    Attributes
    ----------
    proportion_to_cut : float or None
        Override of the project-wide
        `TrimmedMeanSettings.proportion_to_cut` for this channel. Must
        be in ``[0, 0.5)`` if set. Optional; defaults to ``None``,
        meaning inherit.
    """

    model_config = ConfigDict(extra="forbid")

    proportion_to_cut: float | None = Field(default=None, ge=0.0, lt=0.5)


class WinsorizedMeanSettings(BaseModel):
    """Settings for the ``winsorized_mean`` bin-averaging method.

    See `ctd_processing.bin.robust.winsorized_mean`.

    Attributes
    ----------
    limits : float
        Fraction of points clipped to the nearest retained value at each
        tail (by rank) before averaging. Must be in ``[0, 0.5)``.
        Defaults to ``0.2`` (20% at each end).
    """

    model_config = ConfigDict(extra="forbid")

    limits: float = Field(default=0.2, ge=0.0, lt=0.5)


class WinsorizedMeanOverride(BaseModel):
    """One channel's override of the project-wide `WinsorizedMeanSettings`.

    See `BinChannelSettings.winsorized_mean` and
    `resolve_bin_variable_settings`.

    Attributes
    ----------
    limits : float or None
        Override of the project-wide `WinsorizedMeanSettings.limits` for
        this channel. Must be in ``[0, 0.5)`` if set. Optional; defaults
        to ``None``, meaning inherit.
    """

    model_config = ConfigDict(extra="forbid")

    limits: float | None = Field(default=None, ge=0.0, lt=0.5)


class HuberSettings(BaseModel):
    """Settings for the ``huber`` bin-averaging method.

    See `ctd_processing.bin.robust.huber_location`.

    Attributes
    ----------
    k : float
        Huber's tuning constant, in MAD-based scale units: residuals
        within `k` keep full weight, residuals beyond it are
        downweighted proportionally to ``1 / |residual|``. Defaults to
        ``1.345``, the standard choice giving 95% efficiency relative to
        the mean on clean Gaussian data.
    max_iter : int
        Maximum number of IRLS iterations. Defaults to ``100``.
    tol : float
        Convergence tolerance: iteration stops once the location's
        change between passes drops below ``tol * scale``. Defaults to
        ``1e-8``.
    """

    model_config = ConfigDict(extra="forbid")

    k: float = Field(default=1.345, gt=0.0)
    max_iter: int = Field(default=100, ge=1)
    tol: float = Field(default=1e-8, gt=0.0)


class HuberOverride(BaseModel):
    """One channel's override of the project-wide `HuberSettings`.

    See `BinChannelSettings.huber` and `resolve_bin_variable_settings`.

    Attributes
    ----------
    k : float or None
        Override of the project-wide `HuberSettings.k` for this
        channel. Optional; defaults to ``None``, meaning inherit.
    max_iter : int or None
        Override of the project-wide `HuberSettings.max_iter` for this
        channel. Optional; defaults to ``None``, meaning inherit.
    tol : float or None
        Override of the project-wide `HuberSettings.tol` for this
        channel. Optional; defaults to ``None``, meaning inherit.
    """

    model_config = ConfigDict(extra="forbid")

    k: float | None = Field(default=None, gt=0.0)
    max_iter: int | None = Field(default=None, ge=1)
    tol: float | None = Field(default=None, gt=0.0)


class BiweightSettings(BaseModel):
    """Settings for the ``biweight`` bin-averaging method.

    See `ctd_processing.bin.robust.biweight_location`.

    Attributes
    ----------
    c : float
        Tukey's biweight tuning constant, in MAD-based scale units:
        residuals beyond `c` get exactly zero weight. Defaults to
        ``4.685``, the standard choice giving 95% efficiency relative to
        the mean on clean Gaussian data.
    max_iter : int
        Maximum number of IRLS iterations. Defaults to ``100``.
    tol : float
        Convergence tolerance: iteration stops once the location's
        change between passes drops below ``tol * scale``. Defaults to
        ``1e-8``.
    """

    model_config = ConfigDict(extra="forbid")

    c: float = Field(default=4.685, gt=0.0)
    max_iter: int = Field(default=100, ge=1)
    tol: float = Field(default=1e-8, gt=0.0)


class BiweightOverride(BaseModel):
    """One channel's override of the project-wide `BiweightSettings`.

    See `BinChannelSettings.biweight` and `resolve_bin_variable_settings`.

    Attributes
    ----------
    c : float or None
        Override of the project-wide `BiweightSettings.c` for this
        channel. Optional; defaults to ``None``, meaning inherit.
    max_iter : int or None
        Override of the project-wide `BiweightSettings.max_iter` for
        this channel. Optional; defaults to ``None``, meaning inherit.
    tol : float or None
        Override of the project-wide `BiweightSettings.tol` for this
        channel. Optional; defaults to ``None``, meaning inherit.
    """

    model_config = ConfigDict(extra="forbid")

    c: float | None = Field(default=None, gt=0.0)
    max_iter: int | None = Field(default=None, ge=1)
    tol: float | None = Field(default=None, gt=0.0)


class BinChannelSettings(BaseModel):
    """One channel's override of the project-wide bin-averaging method.

    An entry in `BinSettings.channels`, keyed by channel name -- the same
    key namespace as `ProcessSettings.channels`. A channel with no entry
    here inherits `BinSettings.method` and every project-wide per-method
    setting unchanged. Unlike `ChannelSettings.despike`, there is no
    enable/disable flag here: every channel is always bin-averaged by
    some method, whether inherited or overridden (see
    `resolve_bin_variable_settings`).

    Attributes
    ----------
    method : BinMethod or None
        Override of the project-wide `BinSettings.method` for this
        channel. Optional; defaults to ``None``, meaning inherit.
    trimmed_mean : TrimmedMeanOverride
        This channel's overrides of the project-wide
        `BinSettings.trimmed_mean` defaults. Only takes effect when the
        resolved `method` is ``"trimmed_mean"``. Optional; every field
        defaults to ``None``, meaning inherit.
    winsorized_mean : WinsorizedMeanOverride
        This channel's overrides of the project-wide
        `BinSettings.winsorized_mean` defaults. Only takes effect when
        the resolved `method` is ``"winsorized_mean"``. Optional; every
        field defaults to ``None``, meaning inherit.
    huber : HuberOverride
        This channel's overrides of the project-wide `BinSettings.huber`
        defaults. Only takes effect when the resolved `method` is
        ``"huber"``. Optional; every field defaults to ``None``, meaning
        inherit.
    biweight : BiweightOverride
        This channel's overrides of the project-wide
        `BinSettings.biweight` defaults. Only takes effect when the
        resolved `method` is ``"biweight"``. Optional; every field
        defaults to ``None``, meaning inherit.
    """

    model_config = ConfigDict(extra="forbid")

    method: BinMethod | None = None
    trimmed_mean: TrimmedMeanOverride = Field(
        default_factory=TrimmedMeanOverride
    )
    winsorized_mean: WinsorizedMeanOverride = Field(
        default_factory=WinsorizedMeanOverride
    )
    huber: HuberOverride = Field(default_factory=HuberOverride)
    biweight: BiweightOverride = Field(default_factory=BiweightOverride)


class BinSettings(BaseModel):
    """Settings specific to the ``bin`` command.

    See `ctd_processing.process.binning`, which bins every profile passed
    to ``bin`` onto a common grid along `channel`, reduces every other
    channel within each bin using `method` (or that channel's override
    in `channels`, see `resolve_bin_variable_settings`), and stacks the results
    along a new ``profile`` dimension.

    Attributes
    ----------
    channel : str
        Catalog name of the raw or derived variable to bin by (e.g.
        ``"z"``, ``"sea_pressure"`` -- see
        `ctd_processing.variables.catalog`). Naming anything else is an
        error. Defaults to ``"z"`` (height, in meters, negative in
        the ocean -- see
        `ctd_processing.config.DerivedVariablesSettings.z`).
    step : float
        Bin edge spacing, in `channel`'s units. May be negative for a
        decreasing grid, e.g. binning a downcast by `channel` ``"z"``,
        which is negative and decreases with depth. Must not be ``0``.
        Defaults to ``1.0``.
    first : float or None
        The first bin edge. Optional; if unset (the default), computed
        from the data actually being binned: the minimum of `channel`
        across every profile if `step` is positive, or the maximum if
        `step` is negative.
    last : float or None
        The bin edge to reach or pass. Optional; if unset (the default),
        computed the opposite way from `first`: the maximum of `channel`
        across every profile if `step` is positive, or the minimum if
        `step` is negative. Edges are generated as ``first``, ``first +
        step``, ``first + 2 * step``, ... , stopping at the first edge
        that reaches or passes `last` -- so, unlike `numpy.arange`, the
        final bin may slightly overshoot `last`. Must be greater than or
        equal to `first` if `step` is positive, or less than or equal to
        `first` if `step` is negative.
    output_format : {"netcdf", "zarr"}
        File format for the combined, binned dataset written to
        ``paths.binned_directory`` (see
        `ctd_processing.bin.save.save_binned_dataset`). ``"netcdf"``
        (the default) writes a CF-compliant file via `xarray` and
        `h5netcdf`, matching `ProcessSettings.profile_format`'s
        ``"netcdf"`` option and compressed per `netcdf_compression`.
        ``"zarr"`` writes a Zarr store instead, compressed per
        `zarr_compression`.
    netcdf_compression : NetcdfCompressionSettings
        Compression settings applied when `output_format` is
        ``"netcdf"`` (see `NetcdfCompressionSettings`). Optional; every
        field has a default. Ignored when `output_format` is ``"zarr"``.
    zarr_compression : ZarrCompressionSettings
        Compression settings applied when `output_format` is ``"zarr"``
        (see `ZarrCompressionSettings`). Optional; every field has a
        default. Ignored when `output_format` is ``"netcdf"``.
    method : BinMethod
        Project-wide default method used to reduce every other channel's
        values within each bin (see `ctd_processing.bin.robust`).
        ``"mean"`` and ``"median"`` take no parameters; every other
        method's parameters are configured on the matching field below.
        Whether a given channel uses this default or an override is
        configured on that channel's entry in `channels` (see
        `resolve_bin_variable_settings`). Defaults to ``"huber"`` -- a robust
        M-estimator that matches the plain mean's efficiency on clean
        data but resists the occasional non-physical outlier, unlike
        `"mean"`'s 0% breakdown point.
    trimmed_mean : TrimmedMeanSettings
        Project-wide default settings for the ``"trimmed_mean"`` method
        (see `TrimmedMeanSettings`). Only takes effect for a channel
        whose resolved `method` is ``"trimmed_mean"``. Optional; every
        field has a default.
    winsorized_mean : WinsorizedMeanSettings
        Project-wide default settings for the ``"winsorized_mean"``
        method (see `WinsorizedMeanSettings`). Only takes effect for a
        channel whose resolved `method` is ``"winsorized_mean"``.
        Optional; every field has a default.
    huber : HuberSettings
        Project-wide default settings for the ``"huber"`` method (see
        `HuberSettings`). Only takes effect for a channel whose resolved
        `method` is ``"huber"``. Optional; every field has a default.
    biweight : BiweightSettings
        Project-wide default settings for the ``"biweight"`` method (see
        `BiweightSettings`). Only takes effect for a channel whose
        resolved `method` is ``"biweight"``. Optional; every field has a
        default.
    channels : dict[str, BinChannelSettings]
        Per-channel bin-averaging method overrides, keyed the same way
        as `ProcessSettings.channels` (see `BinChannelSettings`); a key
        that is not a catalogued channel variable is ignored with
        a warning. A channel needs no entry here at all; an absent entry
        just means it inherits `method` and every project-wide
        per-method setting unchanged. Defaults to an empty dict.

    Raises
    ------
    ValueError
        If `step` is ``0``, or if `first`/`last` are both given and `last`
        is on the wrong side of `first` for `step`'s sign.
    """

    model_config = ConfigDict(extra="forbid")

    channel: str = "z"
    step: float = 1.0
    first: float | None = None
    last: float | None = None
    output_format: Literal["netcdf", "zarr"] = "netcdf"
    netcdf_compression: NetcdfCompressionSettings = Field(
        default_factory=NetcdfCompressionSettings
    )
    zarr_compression: ZarrCompressionSettings = Field(
        default_factory=ZarrCompressionSettings
    )
    method: BinMethod = "huber"
    trimmed_mean: TrimmedMeanSettings = Field(
        default_factory=TrimmedMeanSettings
    )
    winsorized_mean: WinsorizedMeanSettings = Field(
        default_factory=WinsorizedMeanSettings
    )
    huber: HuberSettings = Field(default_factory=HuberSettings)
    biweight: BiweightSettings = Field(default_factory=BiweightSettings)
    channels: dict[str, BinChannelSettings] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_step_and_range(self) -> "BinSettings":
        """Require a nonzero `step` and, if both are given, a valid range."""
        if self.step == 0:
            raise ValueError("step must not be 0.")
        if self.first is not None and self.last is not None:
            if self.step > 0 and self.last < self.first:
                raise ValueError(
                    f"last ({self.last}) must be >= first ({self.first}) "
                    "when step > 0."
                )
            if self.step < 0 and self.last > self.first:
                raise ValueError(
                    f"last ({self.last}) must be <= first ({self.first}) "
                    "when step < 0."
                )
        return self


class InstrumentSettings(BaseModel):
    """Per-instrument overrides of `ProcessSettings`, keyed by serial number.

    An instrument's serial number is only known once a deployment's
    ``.rsk`` file has actually been read (see
    `ctd_processing.process.build.build_dataset`); it is never inferred
    from a filename. `Settings.instruments` is keyed by that serial
    number, as a string, so an override here follows a physical
    instrument across every deployment it appears in.

    Attributes
    ----------
    process : dict[str, Any]
        A partial, TOML-table-shaped `ProcessSettings` override. Only the
        fields given here are overridden; every other field falls back to
        the project-level `Settings.process` (see
        :func:`resolve_process_settings`). Nested tables (e.g.
        ``raw_channels.<name>``, ``profiles``) merge field-by-field rather
        than replacing the whole table. Not validated as `ProcessSettings`
        until merged with the project-level settings it overrides.
        Defaults to an empty dict, i.e. no overrides.
    """

    model_config = ConfigDict(extra="forbid")

    process: dict[str, Any] = Field(default_factory=dict)


class DeploymentSettings(BaseModel):
    """Per-deployment overrides of `ProcessSettings`, keyed by ``.rsk`` stem.

    `Settings.deployments` is keyed by a deployment's ``.rsk`` filename
    stem (i.e. the filename without its extension), e.g.
    ``"243188_20260809_0304"`` for ``243188_20260809_0304.rsk``. These
    overrides win over any matching `InstrumentSettings` override, which
    in turn wins over the project-level `Settings.process` (see
    :func:`resolve_process_settings`).

    Attributes
    ----------
    process : dict[str, Any]
        A partial, TOML-table-shaped `ProcessSettings` override. Only the
        fields given here are overridden; every other field falls back to
        the project-level `Settings.process` (and any matching
        `InstrumentSettings`). Nested tables (e.g.
        ``raw_channels.<name>``, ``profiles``) merge field-by-field rather
        than replacing the whole table. Not validated as `ProcessSettings`
        until merged with the settings it overrides. Defaults to an empty
        dict, i.e. no overrides.
    """

    model_config = ConfigDict(extra="forbid")

    process: dict[str, Any] = Field(default_factory=dict)


class Settings(BaseSettings):
    """Runtime configuration for ctd_processing.

    This model is the single extension point for every configuration
    option that ``process``, ``bin``, and ``concatenate`` need. Per
    repository convention, every field added here must have a
    corresponding, documented entry in the bundled starter template at
    ``ctd_processing/cli/templates/config.toml``.

    Attributes
    ----------
    project : ProjectSettings
        Project-level metadata attached to every output file, e.g.
        `name`. Optional; every field of `ProjectSettings` has a
        default.
    paths : PathsSettings
        Directory locations for the project's pipeline stages, e.g.
        `rsk_directory`. Required, since none of its fields have a
        default.
    process : ProcessSettings
        Settings specific to the ``process`` command, e.g. `raw_channels`.
        Required, since `ProcessSettings.geolocation` has no default.
    bin : BinSettings
        Settings specific to the ``bin`` command, e.g. `channel`/`step`.
        Optional; every field of `BinSettings` has a default.
    instruments : dict[str, InstrumentSettings]
        Per-instrument overrides of `process`, keyed by instrument serial
        number (see `InstrumentSettings`). Optional; defaults to an empty
        dict, i.e. no overrides. Resolve the effective `ProcessSettings`
        for a given instrument/deployment with
        :func:`resolve_process_settings`.
    deployments : dict[str, DeploymentSettings]
        Per-deployment overrides of `process`, keyed by ``.rsk`` filename
        stem (see `DeploymentSettings`). Optional; defaults to an empty
        dict, i.e. no overrides. These win over any matching
        `instruments` override. Resolve the effective `ProcessSettings`
        for a given instrument/deployment with
        :func:`resolve_process_settings`.
    """

    model_config = SettingsConfigDict(extra="forbid")

    project: ProjectSettings = Field(default_factory=ProjectSettings)
    paths: PathsSettings
    process: ProcessSettings
    bin: BinSettings = Field(default_factory=BinSettings)
    instruments: dict[str, InstrumentSettings] = Field(default_factory=dict)
    deployments: dict[str, DeploymentSettings] = Field(default_factory=dict)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        """Restrict settings sources to explicit constructor keyword arguments.

        ctd_processing sources all configuration from an explicitly loaded
        TOML file plus ``--set`` overrides (see :func:`load_settings`), so
        environment variables, ``.env`` files, and secrets directories are
        deliberately excluded to avoid surprising, implicit configuration.

        Parameters
        ----------
        settings_cls : type[BaseSettings]
            The class being instantiated.
        init_settings : PydanticBaseSettingsSource
            Source representing explicit constructor keyword arguments.
        env_settings : PydanticBaseSettingsSource
            Unused.
        dotenv_settings : PydanticBaseSettingsSource
            Unused.
        file_secret_settings : PydanticBaseSettingsSource
            Unused.

        Returns
        -------
        tuple[PydanticBaseSettingsSource, ...]
            Single-element tuple containing only `init_settings`.
        """
        return (init_settings,)


def parse_overrides(pairs: list[str]) -> dict[str, Any]:
    r"""Parse ``--set`` command line overrides into a nested dictionary.

    Each pair must have the form ``key=value`` or ``section.key=value``,
    where dotted keys build nested dictionaries. `value` is parsed using
    TOML syntax, so it follows the same conventions as the configuration
    file itself (e.g. strings must be quoted, `true`/`false` for booleans).

    Parameters
    ----------
    pairs : list of str
        Override strings as supplied on the command line, e.g.
        ``["section.key=1", "other=\"text\""]``.

    Returns
    -------
    dict[str, Any]
        Nested dictionary of overrides.

    Raises
    ------
    ValueError
        If a pair does not contain ``=``, or if its value is not valid
        TOML syntax.
    """
    overrides: dict[str, Any] = {}
    for pair in pairs:
        key, separator, raw_value = pair.partition("=")
        if not separator:
            raise ValueError(
                f"Invalid --set value {pair!r}; expected key=value."
            )

        try:
            value = tomllib.loads(f"_ = {raw_value}")["_"]
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(
                f"Invalid TOML value in --set {pair!r}: {exc}"
            ) from exc

        target = overrides
        keys = key.split(".")
        for nested_key in keys[:-1]:
            target = target.setdefault(nested_key, {})
        target[keys[-1]] = value

    return overrides


def _deep_merge(
    base: dict[str, Any], overrides: dict[str, Any]
) -> dict[str, Any]:
    """Recursively merge `overrides` into `base`, returning a new dictionary.

    Parameters
    ----------
    base : dict[str, Any]
        The base dictionary.
    overrides : dict[str, Any]
        Dictionary of overrides to merge on top of `base`. Nested dicts
        are merged recursively; other values overwrite the base value.

    Returns
    -------
    dict[str, Any]
        A new, merged dictionary. Neither input is mutated.
    """
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def merge_overrides(data: dict[str, Any], pairs: list[str]) -> dict[str, Any]:
    """Parse ``--set`` overrides and deep-merge them into `data`.

    Parameters
    ----------
    data : dict[str, Any]
        The base configuration dictionary, e.g. parsed from a TOML file.
    pairs : list of str
        Override strings as supplied on the command line. See
        :func:`parse_overrides`.

    Returns
    -------
    dict[str, Any]
        A new dictionary with `pairs` merged on top of `data`. `data` is
        not mutated.

    Raises
    ------
    ValueError
        If any element of `pairs` is malformed. See :func:`parse_overrides`.
    """
    return _deep_merge(data, parse_overrides(pairs))


def resolve_process_settings(
    settings: Settings,
    *,
    serial_number: str | None = None,
    stem: str | None = None,
) -> ProcessSettings:
    """Resolve the effective `ProcessSettings` for an instrument/deployment.

    Starts from `settings.process` and deep-merges in, in order, the
    matching `settings.instruments` override (if `serial_number` is given
    and present) and then the matching `settings.deployments` override
    (if `stem` is given and present) -- so a deployment override wins
    over an instrument override, which wins over the project-level
    default, for any field they both set. Fields left unset at every
    level keep their `ProcessSettings` default.

    Parameters
    ----------
    settings : Settings
        The loaded project settings.
    serial_number : str or None, optional
        Instrument serial number to look up in `settings.instruments`. If
        ``None`` or not present in `settings.instruments`, no instrument
        override is applied.
    stem : str or None, optional
        Deployment ``.rsk`` filename stem to look up in
        `settings.deployments`. If ``None`` or not present in
        `settings.deployments`, no deployment override is applied.

    Returns
    -------
    ProcessSettings
        The resolved, validated settings.

    Raises
    ------
    pydantic.ValidationError
        If the merged overrides do not form valid `ProcessSettings`.
    """
    merged = settings.process.model_dump(mode="json")

    if serial_number is not None:
        instrument = settings.instruments.get(serial_number)
        if instrument is not None:
            merged = _deep_merge(merged, instrument.process)

    if stem is not None:
        deployment = settings.deployments.get(stem)
        if deployment is not None:
            merged = _deep_merge(merged, deployment.process)

    return ProcessSettings.model_validate(merged)


def _channel_variable(table: str, name: str) -> ChannelVariable | None:
    """Look up the raw or derived variable a configuration key names.

    Parameters
    ----------
    table : str
        The configuration table the key came from, e.g.
        ``"process.channels"``; used only in the warning message.
    name : str
        The configuration key.

    Returns
    -------
    ChannelVariable or None
        The catalogued raw, derived or read-or-derive variable named
        `name`, or ``None`` (after logging a warning) if `name` names no
        such variable.
    """
    variable = VARIABLES.get(name)
    if isinstance(variable, RawVariable | DerivedVariable | MaybeRawVariable):
        return variable
    logger.warning(
        "Ignoring [%s.%s]: %r is not a catalogued channel variable.",
        table,
        name,
        name,
    )
    return None


def _raw_variable(table: str, name: str) -> ReadableVariable | None:
    """Look up the readable variable a configuration key names.

    Parameters
    ----------
    table : str
        The configuration table the key came from, e.g.
        ``"process.raw_channels"``; used only in the warning message.
    name : str
        The configuration key.

    Returns
    -------
    ReadableVariable or None
        The catalogued raw or read-or-derive variable named `name`, or
        ``None`` (after logging a warning) if `name` names neither.
    """
    variable = VARIABLES.get(name)
    if isinstance(variable, RawVariable | MaybeRawVariable):
        return variable
    logger.warning(
        "Ignoring [%s.%s]: %r is not a catalogued raw or read-or-derive "
        "variable.",
        table,
        name,
        name,
    )
    return None


type DerivedOutput = DerivedVariable | MaybeRawVariable
"""A variable a `DerivedVariablesSettings` field can select."""

DERIVED_OUTPUT_FLAGS: Mapping[str, DerivedOutput] = types.MappingProxyType(
    {
        "z": catalog.Z,
        "practical_salinity": catalog.PRACTICAL_SALINITY,
        "absolute_salinity": catalog.ABSOLUTE_SALINITY,
        "conservative_temperature": catalog.CONSERVATIVE_TEMPERATURE,
        "potential_density": catalog.DENSITY_ANOMALY,
        "potential_temperature": catalog.POTENTIAL_TEMPERATURE,
        "sound_speed": catalog.SPEED_OF_SOUND,
        "density": catalog.SEA_WATER_DENSITY,
        "spiciness": catalog.SPICINESS,
        "freezing_point": catalog.FREEZING_POINT,
        "thermal_expansion": catalog.THERMAL_EXPANSION_COEFFICIENT,
        "haline_contraction": catalog.HALINE_CONTRACTION_COEFFICIENT,
        "dissolved_oxygen_concentration": (
            catalog.DISSOLVED_OXYGEN_CONCENTRATION
        ),
        "dissolved_oxygen_saturation": catalog.DISSOLVED_OXYGEN_SATURATION,
        "oxygen_per_unit_mass": catalog.OXYGEN_PER_UNIT_MASS,
    }
)
"""The variable each `DerivedVariablesSettings` field selects.

A field selecting a `MaybeRawVariable` also decides that it is derived
rather than read (see `VariableSettings.sources`).
"""

_FLAG_FOR: Mapping[DerivedOutput, str] = types.MappingProxyType(
    {variable: flag for flag, variable in DERIVED_OUTPUT_FLAGS.items()}
)


def _names(variables: Iterable[Variable]) -> list[str]:
    """Return the names of `variables`, in order.

    Parameters
    ----------
    variables : Iterable[Variable]
        The variables to name.

    Returns
    -------
    list[str]
        Each variable's `name`.
    """
    return [variable.name for variable in variables]


@dataclass(frozen=True, eq=False)
class VariableSettings:
    """`ProcessSettings`' per-variable settings, keyed by `Variable`.

    The configuration file names variables by string; this is the same
    information with every name already resolved to its catalog variable
    (see `resolve_variable_settings`), so no code past settings
    resolution looks anything up by name.

    Attributes
    ----------
    read_channels : tuple[ReadableVariable, ...]
        The variables to read from the ``.rsk`` file, or empty to read
        every catalogued raw variable present, plus every read-or-derive
        variable declared raw (see `ProcessSettings.read_channels`).
    raw_channels : Mapping[ReadableVariable, RawChannelSettings]
        Raw-channel processing settings for each configured raw or
        read-or-derive variable (see `ProcessSettings.raw_channels`).
    despike : Mapping[ChannelVariable, DespikeSettings]
        Fully resolved despike settings for every variable configured to
        be despiked (see `ChannelSettings.despike`). A variable with no
        entry is not despiked.
    output_dtypes : Mapping[ChannelVariable, str]
        Per-variable output dtype overrides (see
        `ChannelSettings.output_dtype`).
    default_output_dtype : str
        The project-wide output dtype (see `ProcessSettings.output_dtype`).
    derived_outputs : tuple[DerivedVariable | MaybeRawVariable, ...]
        The variables to compute and write out, in
        `DerivedVariablesSettings` field order (see
        `DERIVED_OUTPUT_FLAGS`). Includes every read-or-derive variable
        selected to be derived.
    atmospheric_pressure : float
        The atmospheric pressure, in dbar, subtracted to give sea pressure
        (see `ProcessSettings.atmospheric_pressure`).
    sources : Sources
        Which component applies to every catalogued read-or-derive
        variable: its raw component if it has a
        `ProcessSettings.raw_channels` entry, its derived component if
        its `DerivedVariablesSettings` field is enabled, else ``None``
        (skipped).
    """

    read_channels: tuple[ReadableVariable, ...]
    raw_channels: Mapping[ReadableVariable, RawChannelSettings]
    despike: Mapping[ChannelVariable, DespikeSettings]
    output_dtypes: Mapping[ChannelVariable, str]
    default_output_dtype: str
    derived_outputs: tuple[DerivedVariable | MaybeRawVariable, ...]
    atmospheric_pressure: float
    sources: Sources

    def __repr__(self) -> str:
        """Unambiguous representation, naming variables instead of dumping them.

        Returns
        -------
        str
            E.g. ``"VariableSettings(read_channels=[], raw_channels=[],
            despike=['temperature'], ...)"``.
        """
        output_dtypes = {v.name: d for v, d in self.output_dtypes.items()}
        return (
            f"{type(self).__name__}("
            f"read_channels={_names(self.read_channels)!r}, "
            f"raw_channels={_names(self.raw_channels)!r}, "
            f"despike={_names(self.despike)!r}, "
            f"output_dtypes={output_dtypes!r}, "
            f"default_output_dtype={self.default_output_dtype!r}, "
            f"derived_outputs={_names(self.derived_outputs)!r}, "
            f"atmospheric_pressure={self.atmospheric_pressure!r}, "
            f"sources={self._source_kinds()!r})"
        )

    def _source_kinds(self) -> dict[str, str]:
        """Describe `sources` by name and kind, for `__repr__`.

        Returns
        -------
        dict[str, str]
            Each read-or-derive variable's name mapped to ``"raw"``,
            ``"derived"`` or ``"skipped"``.
        """
        return {
            variable.name: _source_kind(variable, source)
            for variable, source in self.sources.items()
        }

    def is_read(self, variable: ReadableVariable) -> bool:
        """Whether `variable` is to be read from the ``.rsk`` file.

        Parameters
        ----------
        variable : ReadableVariable
            A raw or read-or-derive variable.

        Returns
        -------
        bool
            ``True`` for a raw variable, or for a read-or-derive variable
            whose source is its raw component.
        """
        if isinstance(variable, MaybeRawVariable):
            return self.sources.get(variable) is variable.raw
        return True

    def __str__(self) -> str:
        """Concise, human-readable summary.

        Returns
        -------
        str
            E.g. ``"VariableSettings: 5 derived output(s), 1 despiked
            variable(s)"``.
        """
        return (
            f"{type(self).__name__}: {len(self.derived_outputs)} derived "
            f"output(s), {len(self.despike)} despiked variable(s)"
        )

    def raw_channel_settings(
        self, variable: ReadableVariable
    ) -> RawChannelSettings:
        """Return `variable`'s raw-channel settings.

        Parameters
        ----------
        variable : ReadableVariable
            The raw or read-or-derive variable to look up.

        Returns
        -------
        RawChannelSettings
            Its configured settings, or `RawChannelSettings`' defaults if
            it has no entry.
        """
        return self.raw_channels.get(variable, RawChannelSettings())

    def output_dtype(self, variable: ChannelVariable) -> str:
        """Return the dtype `variable` is written as.

        Parameters
        ----------
        variable : ChannelVariable
            The variable to look up.

        Returns
        -------
        str
            Its `ChannelSettings.output_dtype` override if set, else
            `default_output_dtype`.
        """
        return self.output_dtypes.get(variable, self.default_output_dtype)


def resolve_variable_settings(
    process_settings: ProcessSettings,
) -> VariableSettings:
    """Resolve every variable name in `process_settings` to its variable.

    This is the one place `ProcessSettings`' string keys are translated
    into catalog variables (see `ctd_processing.variables.catalog`).

    Despike settings are resolved here too: for each
    `process_settings.channels` entry whose `despike` is ``True``, its
    `despiking`'s non-``None`` override fields are deep-merged onto
    `process_settings.despiking` (the project-wide defaults) and
    validated -- the same override mechanism `resolve_process_settings`
    uses for instrument/deployment overrides, applied one level deeper. A
    channel with `despike` left at ``False`` is not despiked at all,
    regardless of what its `despiking` holds.

    A `raw_channels` key that is not a catalogued raw or read-or-derive
    variable, or a `channels` key that is not a catalogued variable that
    can be a channel, is ignored with a warning naming it.

    Each read-or-derive variable's source is resolved here too (see
    `VariableSettings.sources`), and the requested outputs are checked to
    be computable from what is read: every read-or-derive variable they
    depend on must be read or derived (see
    `ctd_processing.variables.model.resolve`).

    Parameters
    ----------
    process_settings : ProcessSettings
        The resolved settings for one deployment (see
        `resolve_process_settings`).

    Returns
    -------
    VariableSettings
        The same settings, keyed by variable.

    Raises
    ------
    ValueError
        If `process_settings.read_channels` names anything that is not a
        catalogued raw variable or a read-or-derive variable declared raw
        -- unlike the other tables, it is an explicit request for data,
        so a bad name is an error; if a read-or-derive variable is
        declared both raw (a `raw_channels` entry) and derived (its
        `DerivedVariablesSettings` field); or if an enabled output needs a
        read-or-derive variable that is neither read nor derived.
    pydantic.ValidationError
        If a channel's merged despike override does not form valid
        `DespikeSettings`.
    """
    raw_channels: dict[ReadableVariable, RawChannelSettings] = {}
    for name, raw_settings in process_settings.raw_channels.items():
        raw = _raw_variable("process.raw_channels", name)
        if raw is not None:
            raw_channels[raw] = raw_settings

    flags = process_settings.derived_variables
    derived_outputs = tuple(
        DERIVED_OUTPUT_FLAGS[field]
        for field in type(flags).model_fields
        if getattr(flags, field)
    )
    sources = _resolve_sources(raw_channels, derived_outputs)
    _check_satisfiable(derived_outputs, sources)

    read_channels: list[ReadableVariable] = []
    for name in process_settings.read_channels:
        variable = VARIABLES.get(name)
        if isinstance(variable, MaybeRawVariable) and (
            sources[variable] is not variable.raw
        ):
            raise ValueError(
                f"process.read_channels: {name!r} is a read-or-derive "
                "variable that is not declared raw; add a "
                f"[process.raw_channels.{name}] table to read it."
            )
        if not isinstance(variable, RawVariable | MaybeRawVariable):
            raise ValueError(
                f"process.read_channels: {name!r} is not a catalogued raw "
                "variable."
            )
        read_channels.append(variable)

    base = process_settings.despiking.model_dump(mode="json")
    despike: dict[ChannelVariable, DespikeSettings] = {}
    output_dtypes: dict[ChannelVariable, str] = {}
    for name, channel_settings in process_settings.channels.items():
        variable = _channel_variable("process.channels", name)
        if variable is None:
            continue
        if channel_settings.output_dtype:
            output_dtypes[variable] = channel_settings.output_dtype
        if channel_settings.despike:
            override = channel_settings.despiking.model_dump(
                mode="json", exclude_none=True
            )
            despike[variable] = DespikeSettings.model_validate(
                _deep_merge(base, override)
            )

    return VariableSettings(
        read_channels=tuple(read_channels),
        raw_channels=types.MappingProxyType(raw_channels),
        despike=types.MappingProxyType(despike),
        output_dtypes=types.MappingProxyType(output_dtypes),
        default_output_dtype=process_settings.output_dtype,
        derived_outputs=derived_outputs,
        atmospheric_pressure=process_settings.atmospheric_pressure,
        sources=sources,
    )


def _source_kind(
    variable: MaybeRawVariable,
    source: RawVariable | DerivedVariable | None,
) -> str:
    """Describe which component `source` is.

    Parameters
    ----------
    variable : MaybeRawVariable
        The read-or-derive variable.
    source : RawVariable or DerivedVariable or None
        Its resolved source.

    Returns
    -------
    str
        ``"raw"``, ``"derived"`` or ``"skipped"``.
    """
    if source is None:
        return "skipped"
    return "raw" if source is variable.raw else "derived"


def _resolve_sources(
    raw_channels: Mapping[ReadableVariable, RawChannelSettings],
    derived_outputs: Iterable[Variable],
) -> Sources:
    """Decide which component applies to each read-or-derive variable.

    Parameters
    ----------
    raw_channels : Mapping[ReadableVariable, RawChannelSettings]
        Resolved raw-channel settings; an entry declares a read-or-derive
        variable raw.
    derived_outputs : Iterable[Variable]
        Resolved outputs; a read-or-derive variable among them is derived.

    Returns
    -------
    Sources
        Every catalogued read-or-derive variable mapped to its raw
        component, its derived component, or ``None`` (skipped).

    Raises
    ------
    ValueError
        If a read-or-derive variable is declared both raw and derived.
    """
    derived = set(derived_outputs)
    sources: dict[MaybeRawVariable, RawVariable | DerivedVariable | None] = {}
    for variable in catalog.MAYBE_RAW_VARIABLES:
        is_raw = variable in raw_channels
        is_derived = variable in derived
        if is_raw and is_derived:
            raise ValueError(
                f"{variable.name} is declared both raw "
                f"([process.raw_channels.{variable.name}]) and derived "
                f"([process.derived_variables].{_FLAG_FOR[variable]} = "
                "true); choose one."
            )
        if is_raw:
            sources[variable] = variable.raw
        elif is_derived:
            sources[variable] = variable.derived
        else:
            sources[variable] = None
    return types.MappingProxyType(sources)


def _check_satisfiable(
    derived_outputs: Iterable[Variable], sources: Sources
) -> None:
    """Check every output's read-or-derive inputs are read or derived.

    Parameters
    ----------
    derived_outputs : Iterable[Variable]
        The enabled outputs.
    sources : Sources
        Resolved sources (see `_resolve_sources`).

    Raises
    ------
    ValueError
        If an output needs a read-or-derive variable that is skipped, or
        needs one to be measured that is instead derived. The message
        names the output, the variable, and how to declare it.
    """
    for output in derived_outputs:
        try:
            resolve([output], sources=sources)
        except UnsatisfiedDependency as exc:
            needed = exc.variable
            raise ValueError(
                f"Cannot compute {output.name}: it needs {needed.name}, "
                f"{_unsatisfied_hint(output, needed, sources)}"
            ) from exc


def _satisfiable(output: Variable, sources: Sources) -> bool:
    """Whether `output` can be computed under `sources`.

    Parameters
    ----------
    output : Variable
        The output to check.
    sources : Sources
        Candidate sources.

    Returns
    -------
    bool
        ``True`` if `resolve` succeeds for `output` alone.
    """
    try:
        resolve([output], sources=sources)
    except UnsatisfiedDependency:
        return False
    return True


def _unsatisfied_hint(
    output: Variable, needed: MaybeRawVariable, sources: Sources
) -> str:
    """Explain why `needed` is unavailable, and how to make it available.

    Only remedies that would actually make `output` computable are
    suggested: deriving `needed` is suggested only if that would work,
    possibly together with declaring the variable its derivation needs
    raw (e.g. derive concentration *and* read saturation).

    Parameters
    ----------
    output : Variable
        The output that cannot be computed.
    needed : MaybeRawVariable
        The read-or-derive variable it needs but cannot get.
    sources : Sources
        Resolved sources.

    Returns
    -------
    str
        The rest of the error message, starting with "which ...".
    """
    raw_table = f"[process.raw_channels.{needed.name}]"
    flag = f"[process.derived_variables].{_FLAG_FOR[needed]}"
    if sources.get(needed) is not None:
        return (
            "which is derived, but must be measured to derive from it. "
            f"Declare it raw with a {raw_table} table instead of setting "
            f"{flag} = true."
        )
    remedies = [f"declare it raw with a {raw_table} table"]
    derived_sources = {**sources, needed: needed.derived}
    try:
        resolve([output], sources=derived_sources)
        remedies.append(f"derive it with {flag} = true")
    except UnsatisfiedDependency as exc:
        # Deriving `needed` needs another read-or-derive variable measured.
        further = exc.variable
        if derived_sources.get(further) is None and _satisfiable(
            output, {**derived_sources, further: further.raw}
        ):
            remedies.append(
                f"derive it with {flag} = true and declare {further.name} "
                f"raw with a [process.raw_channels.{further.name}] table"
            )
    return (
        f"which is neither read nor derived. To fix, {' or '.join(remedies)}."
    )


_BIN_METHOD_SETTINGS: dict[BinMethod, type[BaseModel]] = {
    "trimmed_mean": TrimmedMeanSettings,
    "winsorized_mean": WinsorizedMeanSettings,
    "huber": HuberSettings,
    "biweight": BiweightSettings,
}

type ResolvedBinMethod = tuple[BinMethod, BaseModel | None]
"""A bin-averaging method and its resolved settings (``None`` if none)."""


def _resolve_bin_method(
    settings: BinSettings, channel_settings: BinChannelSettings | None
) -> ResolvedBinMethod:
    """Resolve one channel's bin-averaging method and its settings.

    If `channel_settings` is given and its `BinChannelSettings.method` is
    set, that override wins, else `settings.method` (the project-wide
    default) applies -- every channel resolves to *some* method, unlike
    despike settings, which a channel may opt out of entirely. If the
    resolved method takes settings (every method except ``"mean"`` and
    ``"median"``), deep-merges `channel_settings`' non-``None`` override
    fields for that method onto the project-wide defaults for the same
    method and validates the result.

    Parameters
    ----------
    settings : BinSettings
        Settings providing the project-wide `BinSettings.method` and
        per-method defaults.
    channel_settings : BinChannelSettings or None
        The channel's own overrides, or ``None`` if it has none.

    Returns
    -------
    ResolvedBinMethod
        The resolved method, and its resolved settings -- ``None`` for
        ``"mean"``/``"median"``, which take no parameters.

    Raises
    ------
    pydantic.ValidationError
        If the merged override does not form valid settings for the
        resolved method.
    """
    method = settings.method
    if channel_settings is not None and channel_settings.method is not None:
        method = channel_settings.method

    settings_type = _BIN_METHOD_SETTINGS.get(method)
    if settings_type is None:
        return method, None

    base = getattr(settings, method).model_dump(mode="json")
    if channel_settings is not None:
        override = getattr(channel_settings, method).model_dump(
            mode="json", exclude_none=True
        )
        base = _deep_merge(base, override)
    return method, settings_type.model_validate(base)


@dataclass(frozen=True, eq=False)
class BinVariableSettings:
    """`BinSettings`' per-variable settings, keyed by `Variable`.

    See `resolve_bin_variable_settings`.

    Attributes
    ----------
    channel : ChannelVariable
        The variable to bin by (see `BinSettings.channel`).
    methods : Mapping[ChannelVariable, ResolvedBinMethod]
        The resolved method of every variable with a `BinSettings.channels`
        override.
    default_method : ResolvedBinMethod
        The resolved project-wide method, used for every other variable.
    """

    channel: ChannelVariable
    methods: Mapping[ChannelVariable, ResolvedBinMethod]
    default_method: ResolvedBinMethod

    def __repr__(self) -> str:
        """Unambiguous representation.

        Returns
        -------
        str
            E.g. ``"BinVariableSettings(channel='z', methods={},
            default_method='huber')"``.
        """
        methods = {v.name: m for v, (m, _) in self.methods.items()}
        return (
            f"{type(self).__name__}(channel={self.channel.name!r}, "
            f"methods={methods!r}, default_method={self.default_method[0]!r})"
        )

    def __str__(self) -> str:
        """Concise, human-readable summary.

        Returns
        -------
        str
            E.g. ``"BinVariableSettings: bin by z, default method huber"``.
        """
        return (
            f"{type(self).__name__}: bin by {self.channel.name}, default "
            f"method {self.default_method[0]}"
        )

    def method(self, variable: ChannelVariable) -> ResolvedBinMethod:
        """Return the bin-averaging method and settings for `variable`.

        Parameters
        ----------
        variable : ChannelVariable
            The variable to look up.

        Returns
        -------
        ResolvedBinMethod
            Its override if configured, else `default_method`.
        """
        return self.methods.get(variable, self.default_method)


def resolve_bin_variable_settings(settings: BinSettings) -> BinVariableSettings:
    """Resolve every variable name in `settings` to its variable.

    Parameters
    ----------
    settings : BinSettings
        The bin settings to resolve.

    Returns
    -------
    BinVariableSettings
        The same settings, keyed by variable. A `settings.channels` key
        that is not a catalogued channel variable is ignored with a
        warning naming it.

    Raises
    ------
    ValueError
        If `settings.channel` is not a catalogued channel variable.
    pydantic.ValidationError
        If a channel's merged override does not form valid settings for
        its resolved method.
    """
    channel = VARIABLES.get(settings.channel)
    if not isinstance(
        channel, RawVariable | DerivedVariable | MaybeRawVariable
    ):
        raise ValueError(
            f"bin.channel: {settings.channel!r} is not a catalogued raw or "
            "derived variable."
        )
    methods: dict[ChannelVariable, ResolvedBinMethod] = {}
    for name, channel_settings in settings.channels.items():
        variable = _channel_variable("bin.channels", name)
        if variable is not None:
            methods[variable] = _resolve_bin_method(settings, channel_settings)
    return BinVariableSettings(
        channel=channel,
        methods=types.MappingProxyType(methods),
        default_method=_resolve_bin_method(settings, None),
    )


def _validate_declared_overrides(settings: Settings) -> None:
    """Eagerly validate every declared instrument/deployment override.

    Each `settings.instruments`/`settings.deployments` entry is merged
    onto `settings.process` and validated on its own -- independently of
    every other entry -- so a typo'd or invalid override fails fast at
    config-load time rather than only when that specific instrument or
    deployment is later processed. The project-wide settings and each
    override are additionally resolved via `resolve_variable_settings`, so
    a bad per-channel despike override (e.g. an even
    `reference_window_length`), a read-or-derive variable declared both
    raw and derived, or an output whose inputs are neither read nor
    derived also fails here rather than at first use. This does not validate
    every instrument x deployment combination (which one recorded which
    deployment is only known once a ``.rsk`` file is actually read), so a
    genuine conflict between an instrument and a deployment override can
    still only surface at processing time.

    Parameters
    ----------
    settings : Settings
        The loaded project settings.

    Raises
    ------
    ValueError
        If the project-wide settings or any declared override do not
        resolve (see `resolve_variable_settings`). A
        `pydantic.ValidationError` (a `ValueError`) if one does not form
        valid `ProcessSettings` (or, for `channels.*.despiking`,
        `DespikeSettings`). An override's error is annotated with a note
        identifying the offending ``[instruments.*]``/``[deployments.*]``
        table.
    """
    resolve_variable_settings(resolve_process_settings(settings))

    for serial_number in settings.instruments:
        try:
            resolved = resolve_process_settings(
                settings, serial_number=serial_number
            )
            resolve_variable_settings(resolved)
        except ValueError as exc:
            exc.add_note(f"in [instruments.{serial_number}.process]")
            raise

    for stem in settings.deployments:
        try:
            resolved = resolve_process_settings(settings, stem=stem)
            resolve_variable_settings(resolved)
        except ValueError as exc:
            exc.add_note(f"in [deployments.{stem}.process]")
            raise


def load_settings(
    config_path: Path | None = None, set_: list[str] | None = None
) -> Settings:
    """Load :class:`Settings` from a TOML configuration file and CLI overrides.

    Parameters
    ----------
    config_path : pathlib.Path or None, optional
        Path to a TOML configuration file to load. If ``None`` (default),
        no file is read.
    set_ : list of str or None, optional
        ``--set key=value`` override strings to apply on top of
        `config_path` (or on top of field defaults if `config_path` is
        ``None``). See :func:`parse_overrides` for syntax.

    Returns
    -------
    Settings
        The loaded and validated settings. Relative
        ``paths.rsk_directory``, ``paths.profiles_directory``,
        ``paths.binned_directory``, (when given) ``paths.concatenated_file``,
        ``paths.log_file``, and ``paths.error_log_file``, and (when given)
        ``process.geolocation.external_dataset_path`` values are resolved
        against the directory containing `config_path` (or the current
        working directory if `config_path` is ``None``), so a project's
        config resolves correctly regardless of where it is loaded from.

    Raises
    ------
    FileNotFoundError
        If `config_path` is given but does not point to an existing file.
    ValueError
        If `set_` contains a malformed override. See :func:`parse_overrides`.
    pydantic.ValidationError
        If the merged configuration contains unknown or invalid keys, or
        if any declared ``[instruments.*]``/``[deployments.*]`` override
        does not form valid `ProcessSettings` once merged onto `process`
        (see :func:`resolve_process_settings`).
    """
    data: dict[str, Any] = {}
    if config_path is not None:
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Configuration file not found: {config_path}"
            )
        data = tomllib.loads(config_path.read_text(encoding="utf-8"))

    if set_:
        data = merge_overrides(data, set_)

    settings = Settings.model_validate(data)
    _validate_declared_overrides(settings)

    base_dir = config_path.parent if config_path is not None else Path.cwd()
    settings.paths.rsk_directory = base_dir / settings.paths.rsk_directory
    settings.paths.profiles_directory = (
        base_dir / settings.paths.profiles_directory
    )
    settings.paths.binned_directory = base_dir / settings.paths.binned_directory
    if settings.paths.concatenated_file is not None:
        settings.paths.concatenated_file = (
            base_dir / settings.paths.concatenated_file
        )
    if settings.paths.log_file is not None:
        settings.paths.log_file = base_dir / settings.paths.log_file
    if settings.paths.error_log_file is not None:
        settings.paths.error_log_file = base_dir / settings.paths.error_log_file
    if settings.process.geolocation.external_dataset_path is not None:
        settings.process.geolocation.external_dataset_path = (
            base_dir / settings.process.geolocation.external_dataset_path
        )

    return settings
