"""Build a `Dataset` out of an opened `pyrsktools.RSK`."""

import datetime
import logging
from collections.abc import Sequence
from pathlib import Path

import pyrsktools

from ctd_processing.config import ProjectSettings
from ctd_processing.logging_utils import log_verbose
from ctd_processing.process.channel import Channel
from ctd_processing.process.dataset import Dataset
from ctd_processing.variables.catalog import RAW_VARIABLES
from ctd_processing.variables.model import (
    MaybeRawVariable,
    ReadableVariable,
    Sources,
    raw_source,
)

logger = logging.getLogger(__name__)

__all__ = ["build_dataset"]


def _sampling_period_seconds(rsk: pyrsktools.RSK) -> float | None:
    """Best-effort sampling period, in seconds, from `rsk.scheduleInfos`.

    Parameters
    ----------
    rsk : pyrsktools.RSK
        The opened dataset to inspect.

    Returns
    -------
    float or None
        The first schedule's sampling period in seconds, or ``None`` if
        `rsk.scheduleInfos` is empty or its first entry doesn't expose a
        `samplingperiod` method (e.g. non-continuous logging modes).
    """
    if not rsk.scheduleInfos:
        return None
    samplingperiod = getattr(rsk.scheduleInfos[0], "samplingperiod", None)
    if samplingperiod is None:
        return None
    return samplingperiod()


def build_dataset(
    rsk: pyrsktools.RSK,
    file: Path,
    project: ProjectSettings,
    read_channels: Sequence[ReadableVariable] = (),
    start_time: datetime.datetime | None = None,
    end_time: datetime.datetime | None = None,
    sources: Sources | None = None,
) -> Dataset:
    """Build a `Dataset` from an opened, read `pyrsktools.RSK`.

    Only channels that are catalogued raw variables are read (see
    `ctd_processing.variables.catalog.RAW_VARIABLES`): each is matched by
    its pyrsktools ``longName`` and added under its `RawVariable`. A
    read-or-derive variable (`MaybeRawVariable`) is read, and added under
    the `MaybeRawVariable` itself, only if `sources` selects its raw
    component; otherwise its channel is skipped even if present -- it is
    to be derived (and a pyrsktools/Ruskin-derived value stored under the
    same name must not be mistaken for a measured one) or not used at
    all. Every other channel -- a quantity RBR's Ruskin software or pyrsktools
    derived and stored in the file (e.g. salinity, sea pressure, depth),
    or a sensor not yet in the catalog -- is skipped, with one INFO log
    naming them. The file's units for each channel are checked against the
    raw variable's accepted spellings, since the variable's CF metadata
    states the units its data is in.

    Parameters
    ----------
    rsk : pyrsktools.RSK
        The dataset to read. Must already have had `RSK.open()` and
        `readdata()` called (as `ctd_processing.process.process_deployment`
        does inline), so that `instrument`, `epoch`, and `deployment` are
        populated.
    file : pathlib.Path
        The `.rsk` file `rsk` was read from, recorded in `metadata` for
        provenance.
    project : ProjectSettings
        Project metadata to attach to the returned Dataset.
    read_channels : Sequence[ReadableVariable], optional
        Restrict extraction to exactly these variables (see
        `ctd_processing.config.ProcessSettings.read_channels`). Optional;
        if empty (the default), every catalogued raw variable with data
        present in this schedule is extracted, plus every read-or-derive
        variable `sources` declares raw.
    start_time, end_time : datetime.datetime or None, optional
        The bounds (see `ctd_processing.config.ProcessSettings.start_time`/
        `end_time`) `rsk`'s `readdata` was actually called with, if any --
        recorded into `metadata` as `read_start_time`/`read_end_time` for
        provenance, purely for recording; `rsk.data` is trusted to already
        reflect them. Optional; defaults to ``None`` (no restriction was
        applied).
    sources : Sources or None, optional
        Which component applies to each read-or-derive variable (see
        `ctd_processing.config.VariableSettings.sources`). Optional;
        defaults to ``None``, meaning no read-or-derive variable is read.

    Returns
    -------
    Dataset
        A Dataset whose `time` channel is `rsk.data["timestamp"]`, with
        every catalogued raw variable present (restricted to
        `read_channels`, if given) added as a channel, and `metadata`
        populated with deployment/instrument provenance.

    Raises
    ------
    ValueError
        If `rsk.instrument`, `rsk.epoch`, or `rsk.deployment` is ``None``
        (i.e. `rsk` was not opened and read first), if `read_channels`
        names a variable not found among `rsk.channels` with data
        present in this schedule, or if a variable's channel is recorded
        in units its `RawVariable.source_units` does not accept.
    """
    if rsk.instrument is None or rsk.epoch is None or rsk.deployment is None:
        raise ValueError(
            "rsk is missing instrument/epoch/deployment metadata; "
            "call RSK.open() and readdata() first."
        )

    time = Channel(data=rsk.data["timestamp"])
    dataset = Dataset(time=time)
    dataset.metadata.update(
        {
            "source_file": str(file),
            "instrument_model": rsk.instrument.model,
            "instrument_serial_number": rsk.instrument.serialID,
            "instrument_firmware_version": rsk.instrument.firmwareVersion,
            "deployment_start_time": rsk.epoch.startTime,
            "deployment_end_time": rsk.epoch.endTime,
            "deployment_comment": rsk.deployment.comment,
            "project_name": project.name,
            "sampling_period_seconds": _sampling_period_seconds(rsk),
            "read_start_time": start_time,
            "read_end_time": end_time,
        }
    )
    dataset.record(f"read from {file}")
    log_verbose(logger, "read from %s", file)

    sources = sources or {}
    requested = set(read_channels) if read_channels else None
    found: set[ReadableVariable] = set()
    skipped: list[str] = []
    not_declared_raw: list[str] = []

    data_field_names = rsk.data.dtype.names or ()
    for rsk_channel in rsk.channels:
        if rsk_channel.longName not in data_field_names:
            logger.debug(
                "Skipping channel %r: not present in this schedule's data.",
                rsk_channel.longName,
            )
            continue

        variable = RAW_VARIABLES.get(rsk_channel.longName)
        if variable is None:
            skipped.append(rsk_channel.longName)
            continue
        if isinstance(variable, MaybeRawVariable) and (
            sources.get(variable) is not variable.raw
        ):
            not_declared_raw.append(rsk_channel.longName)
            continue
        if requested is not None and variable not in requested:
            continue
        found.add(variable)

        source_units = raw_source(variable).source_units
        units = {rsk_channel.units, rsk_channel.unitsPlainText}
        if not units & source_units:
            raise ValueError(
                f"Channel {rsk_channel.longName!r} in {file} is recorded in "
                f"units {rsk_channel.unitsPlainText or rsk_channel.units!r}, "
                f"but {variable.name!r} expects one of "
                f"{sorted(source_units)!r}."
            )

        channel = Channel(
            data=rsk.data[rsk_channel.longName],
            metadata={"source_channel_name": rsk_channel.longName},
        )
        dataset.add_channel(variable, channel)
        log_verbose(logger, "added channel %r", variable.name)

    if skipped:
        logger.info(
            "Not reading %d channel(s) that are not catalogued raw "
            "variables: %s",
            len(skipped),
            ", ".join(skipped),
        )
    if not_declared_raw:
        logger.info(
            "Not reading %d read-or-derive channel(s) not declared raw in "
            "[process.raw_channels]: %s",
            len(not_declared_raw),
            ", ".join(not_declared_raw),
        )

    if requested is not None:
        missing = requested - found
        if missing:
            raise ValueError(
                f"read_channels requested variable(s) not found in {file}: "
                f"{sorted(variable.name for variable in missing)!r}."
            )

    return dataset
