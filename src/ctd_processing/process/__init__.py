"""Processing pipeline: turn raw ``.rsk`` deployments into extracted profiles.

Sister package to :mod:`ctd_processing.cli`. :func:`process_deployment_files`
is the entry point that :mod:`ctd_processing.cli.process` calls with the
full batch of resolved ``.rsk`` deployment files; :func:`process_deployment`
is the per-deployment worker it dispatches to. The rest of this package
holds the supporting implementation (reading deployments, identifying and
extracting profiles, attaching a position and computing TEOS-10 derived
variables with `gsw`, and writing CF-compliant output) that
:func:`process_deployment` uses.
"""

import logging
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pyrsktools
import xarray as xr

from ctd_processing.config import (
    Settings,
    resolve_process_settings,
    resolve_variable_settings,
)
from ctd_processing.logging_utils import log_verbose
from ctd_processing.process.build import build_dataset
from ctd_processing.process.ct_lag import process_ct_lag
from ctd_processing.process.derived_variables import compute_variables
from ctd_processing.process.geolocation import attach_geolocation_to_profiles
from ctd_processing.process.profiles import find_profiles, resolve_cast_slices
from ctd_processing.process.raw_channels import process_raw_channels
from ctd_processing.process.save import save_profile
from ctd_processing.variables.catalog import (
    ATMOSPHERIC_PRESSURE_REFERENCE,
    SEA_PRESSURE,
)

logger = logging.getLogger(__name__)

__all__ = ["process_deployment", "process_deployment_files"]


def process_deployment(
    file: Path,
    profiles_directory: Path,
    settings: Settings,
) -> None:
    """Process one ``.rsk`` deployment into extracted profile files.

    Opens the deployment via `pyrsktools.RSK`, but does not read its data
    yet -- `RSK.open()` alone already populates `instrument`/`deployment`/
    `epoch`/`channels`, including the instrument's serial number, off
    `rsk.instrument.serialID` (never inferred from a filename). That's
    enough to resolve the effective `ProcessSettings` for this deployment
    while the file is still open
    (see :func:`ctd_processing.config.resolve_process_settings`), so
    `process_settings.start_time`/`end_time` can then bound `rsk.readdata`
    itself -- excluding samples outside that window from ever being read
    into memory at all, rather than reading everything and pruning
    afterward. It also resolves every variable name in the settings to
    its catalog variable once (see
    :func:`ctd_processing.config.resolve_variable_settings`), reused for
    the rest of the deployment -- which is also what lets
    `process_settings.read_channels` restrict which raw variables
    `build_dataset` extracts once the data is read. It then builds the
    `Dataset` from the catalogued raw variables (see
    `ctd_processing.process.build.build_dataset`), applies configured
    raw-channel processing (`raw_channels`) and despiking to every raw
    channel, computes `sea_pressure` from `absolute_pressure` and
    `process_settings.atmospheric_pressure` (recorded in the dataset's
    metadata; see
    :func:`ctd_processing.process.derived_variables.compute_variables`),
    identifies
    turnaround cycles from it using `profiles` (both the downcast and
    upcast of every cycle, regardless of `profiles.direction` -- see
    :func:`ctd_processing.process.profiles.find_profiles`), and resolves
    each cycle into the cast(s) `profiles.direction` selects (see
    :func:`ctd_processing.process.profiles.resolve_cast_slices` -- never
    including the dwell between a cycle's downcast and upcast). If
    configured (`ct_lag`), a deployment-wide conductivity/temperature lag
    correction is then calculated and applied using only those resolved
    spans -- the same data that ends up in the output, not the full,
    unresolved cycles. Finally, every resolved cast is extracted from the
    full-deployment `Dataset` (`Dataset.subset`) into its own profile
    `Dataset`, all of them attached with a position via
    :func:`ctd_processing.process.geolocation.attach_geolocation_to_profiles`,
    then passed *together* through
    :func:`ctd_processing.process.derived_variables.compute_variables`,
    which computes and despikes the configured derived variables (and only
    the intermediates they need) one quantity at a time across every
    profile in the deployment -- despiking pools its
    rejection-threshold fit across every cast, so it needs every profile's
    value for one quantity at once, not one profile fully processed before
    the next starts. Each processed profile is then written into a
    per-deployment subdirectory of `profiles_directory` in
    `process_settings.profile_format` (see
    :func:`ctd_processing.process.save.save_profile`). With
    `profiles.direction` set to ``"both"``, one identified cycle yields
    two separate profiles (downcast and upcast), so the number of
    profiles written can exceed the number of cycles logged as
    "Identified". If
    `process_settings.geolocation.external_dataset_path` is set, that
    dataset is opened once for the whole deployment and reused across
    every profile, rather than once per profile.
    Once the `Dataset` is built, the underlying `pyrsktools.RSK` object
    is no longer referenced and is free to be garbage collected -- every
    later step operates purely on the `Dataset`.

    Parameters
    ----------
    file : pathlib.Path
        The ``.rsk`` deployment file to process. Should be a private
        copy (see :func:`process_deployment_files`), since later steps
        may run write-capable `pyrsktools.RSK` methods against it. Its
        filename stem is used to look up a matching
        ``settings.deployments`` override.
    profiles_directory : pathlib.Path
        Directory to write extracted profile files into.
    settings : Settings
        The project's full settings, used to resolve this deployment's
        effective `ProcessSettings` (see
        :func:`ctd_processing.config.resolve_process_settings`) and to
        supply `settings.project` metadata.
    """
    logger.info("Reading deployment: %s", file)
    with pyrsktools.RSK(str(file)) as rsk:
        logger.debug("Opening RSK file: %s", file)
        process_settings = resolve_process_settings(
            settings,
            serial_number=str(rsk.instrument.serialID),  # ty: ignore
            stem=file.stem,
        )
        if (
            process_settings.start_time is not None
            or process_settings.end_time is not None
        ):
            logger.info(
                "Restricting %s to time range [%s, %s]",
                file,
                process_settings.start_time,
                process_settings.end_time,
            )
        t1 = (
            np.datetime64(process_settings.start_time)
            if process_settings.start_time is not None
            else None
        )
        t2 = (
            np.datetime64(process_settings.end_time)
            if process_settings.end_time is not None
            else None
        )
        rsk.readdata(t1, t2)
    variable_settings = resolve_variable_settings(process_settings)
    dataset = build_dataset(
        rsk,
        file,
        settings.project,
        variable_settings.read_channels,
        process_settings.start_time,
        process_settings.end_time,
        variable_settings.sources,
    )
    dataset = process_raw_channels(dataset, variable_settings)
    dataset.metadata[ATMOSPHERIC_PRESSURE_REFERENCE.name] = (
        variable_settings.atmospheric_pressure
    )
    (dataset,) = compute_variables(
        [dataset],
        [SEA_PRESSURE],
        variable_settings.despike,
        variable_settings.sources,
    )
    profiles = find_profiles(dataset, process_settings.profiles)
    logger.info("Identified %d profile(s) in %s", len(profiles), file)

    cast_slices = [
        cast_slice
        for profile in profiles
        for cast_slice in resolve_cast_slices(
            profile, process_settings.profiles.direction
        )
    ]
    dataset = process_ct_lag(dataset, cast_slices, process_settings.ct_lag)
    total = len(cast_slices)
    geolocation = process_settings.geolocation
    external_dataset = None
    if geolocation.external_dataset_path is not None:
        external_dataset = xr.open_dataset(geolocation.external_dataset_path)
    profile_paths = []
    try:
        profile_datasets = []
        for index, cast_slice in enumerate(cast_slices):
            description = (
                f"extracted profile {index + 1} of {total} "
                f"(samples {cast_slice.start}:{cast_slice.stop})"
            )
            profile_datasets.append(dataset.subset(cast_slice, description))
            log_verbose(logger, description)

        profile_datasets = attach_geolocation_to_profiles(
            profile_datasets, geolocation, external_dataset
        )
        profile_datasets = compute_variables(
            profile_datasets,
            variable_settings.derived_outputs,
            variable_settings.despike,
            variable_settings.sources,
        )

        for index, profile_dataset in enumerate(profile_datasets):
            path = save_profile(
                dataset,
                profile_dataset,
                index,
                profiles_directory,
                process_settings,
                variable_settings,
            )
            profile_paths.append(path)
    finally:
        if external_dataset is not None:
            external_dataset.close()

    logger.info(
        "Wrote %d profile file(s) to %s", len(profile_paths), profiles_directory
    )
    logger.debug("Built dataset: %s", dataset)


def _copy_deployment(source: Path, destination: Path) -> Path:
    """Copy `source` to `destination`, creating parent directories as needed.

    Parameters
    ----------
    source : pathlib.Path
        File to copy.
    destination : pathlib.Path
        Destination path for the copy. Its parent directory is created
        if it does not already exist.

    Returns
    -------
    pathlib.Path
        `destination`.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy2(source, destination))


def process_deployment_files(
    deployment_files: list[Path],
    profiles_directory: Path,
    settings: Settings,
) -> None:
    """Copy deployments into a private temp directory and process concurrently.

    Each deployment file is copied into its own subdirectory of a
    shared temporary directory (preserving its original filename), and
    :func:`process_deployment` is dispatched on that copy as soon as
    its copy completes, without waiting for the other copies to
    finish. Copying runs on a thread pool since it is I/O-bound, so
    copying one deployment overlaps with processing another. The
    temporary directory and all copies are removed once every
    deployment has been attempted.

    Parameters
    ----------
    deployment_files : list[pathlib.Path]
        The ``.rsk`` deployment files to process.
    profiles_directory : pathlib.Path
        Directory to write extracted profile files into.
    settings : Settings
        The project's full settings, forwarded to :func:`process_deployment`
        so it can resolve each deployment's effective `ProcessSettings`
        (instrument/deployment overrides can only be resolved per file,
        once that file's instrument serial number is known).

    Raises
    ------
    ExceptionGroup
        If one or more deployments failed to copy or process. Every
        deployment is still attempted regardless of earlier failures;
        the failures are collected and raised together once all
        deployments have been attempted.
    """
    errors: list[Exception] = []

    with tempfile.TemporaryDirectory(
        prefix="ctd_processing_", ignore_cleanup_errors=True
    ) as tmp_dir:
        tmp_root = Path(tmp_dir)
        with ThreadPoolExecutor() as executor:
            future_to_file = {
                executor.submit(
                    _copy_deployment, file, tmp_root / str(index) / file.name
                ): file
                for index, file in enumerate(deployment_files)
            }
            for future in as_completed(future_to_file):
                deployment_file = future_to_file[future]
                try:
                    copy_path = future.result()
                    process_deployment(copy_path, profiles_directory, settings)
                except Exception as exc:
                    logger.exception(
                        "Failed to process deployment: %s", deployment_file
                    )
                    exc.add_note(
                        f"while processing deployment: {deployment_file}"
                    )
                    errors.append(exc)

    if errors:
        raise ExceptionGroup(
            f"Failed to process {len(errors)} of {len(deployment_files)} "
            "deployment(s).",
            errors,
        )
