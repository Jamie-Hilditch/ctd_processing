"""Compute derived variables across a set of datasets, on demand.

`compute_variables` computes the requested derived variables (see
`ctd_processing.variables.catalog`) for every dataset passed to it, and
only what they need: each output's dependencies are resolved through the
catalog's dependency graph (see `ctd_processing.variables.model.resolve`),
and an intermediate is computed only when an output depends on it and it
is not already present as a channel. A channel that already exists -- e.g.
`sea_pressure`, computed for the whole deployment before profiles are
extracted -- is read rather than recomputed, so the `Dataset` itself acts
as the cache.

It is called twice per deployment by
`ctd_processing.process.process_deployment`: once on the full deployment
`Dataset` for `sea_pressure` (needed to find profiles), and once on every
extracted, geolocated profile for the configured derived outputs (see
`ctd_processing.config.VariableSettings.derived_outputs`).

If despike settings have an entry for a computed variable, it is despiked
immediately after it is computed -- across every dataset at once, pooling
the rejection-threshold fit across all of them (see
`ctd_processing.process.despike.despike_arrays`) -- and before anything
else uses it. E.g. `practical_salinity` is despiked before it feeds
`absolute_salinity`. This is why the engine proceeds variable by variable
across every dataset rather than dataset by dataset: a pooled fit needs
every dataset's values for one variable at the same time.
"""

import logging
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy.typing as npt

from ctd_processing.config import DespikeSettings
from ctd_processing.logging_utils import log_verbose
from ctd_processing.process.channel import Channel
from ctd_processing.process.dataset import Dataset
from ctd_processing.process.despike import (
    describe_rejection_threshold,
    despike_arrays,
)
from ctd_processing.variables.model import (
    ChannelVariable,
    DerivedVariable,
    MetadataVariable,
    RawVariable,
    Variable,
    resolve,
)

logger = logging.getLogger(__name__)

__all__ = ["compute_variables"]


def _has(dataset: Dataset, variable: Variable) -> bool:
    """Whether `variable`'s value is present in `dataset`.

    Parameters
    ----------
    dataset : Dataset
        The dataset to inspect.
    variable : Variable
        The variable to look for.

    Returns
    -------
    bool
        For a `MetadataVariable`, whether `dataset.metadata` holds a
        non-``None`` value under its name; otherwise whether
        `dataset.channels` has a channel for it.
    """
    if isinstance(variable, MetadataVariable):
        return dataset.metadata.get(variable.name) is not None
    return variable in dataset.channels


def _read(dataset: Dataset, variable: Variable) -> Any:
    """Read `variable`'s value from `dataset`.

    Parameters
    ----------
    dataset : Dataset
        The dataset to read from. Must hold `variable` (see `_has`).
    variable : Variable
        The variable to read.

    Returns
    -------
    Any
        The scalar from `dataset.metadata` for a `MetadataVariable`;
        the channel's data array for a raw or derived variable.

    Raises
    ------
    TypeError
        If `variable` is none of the three kinds of variable.
    """
    if isinstance(variable, MetadataVariable):
        return dataset.metadata[variable.name]
    if isinstance(variable, RawVariable | DerivedVariable):
        return dataset.channels[variable].data
    raise TypeError(f"Cannot read {variable!r}: unknown kind of variable.")


def _check_inputs(
    datasets: Sequence[Dataset],
    inputs: Sequence[Variable],
    outputs: Sequence[DerivedVariable],
    available: Callable[[Variable], bool],
) -> None:
    """Raise if any dataset lacks a variable that must be read, not computed.

    Parameters
    ----------
    datasets : Sequence[Dataset]
        The datasets being processed.
    inputs : Sequence[Variable]
        The variables that will be read rather than computed.
    outputs : Sequence[DerivedVariable]
        The requested outputs, used to name which ones need a missing
        input.
    available : Callable[[Variable], bool]
        The availability predicate passed to `resolve`.

    Raises
    ------
    ValueError
        If any dataset lacks one of `inputs`. The message names the
        missing variable and every requested output that depends on it.
    """
    for variable in inputs:
        if all(_has(dataset, variable) for dataset in datasets):
            continue
        needing = [
            output.name
            for output in outputs
            if variable in resolve([output], available)
        ]
        where = (
            f"dataset.metadata has no {variable.name}"
            if isinstance(variable, MetadataVariable)
            else f"dataset has no {variable.name} channel"
        )
        raise ValueError(f"Cannot compute {', '.join(needing)}: {where}.")


def _maybe_despike(
    datasets: Sequence[Dataset],
    variable: DerivedVariable,
    values: list[npt.NDArray[Any]],
    despike: Mapping[ChannelVariable, DespikeSettings],
) -> list[npt.NDArray[Any]]:
    """Despike `values` (one array per dataset) if `variable` is configured.

    Fits one rejection threshold pooled across every dataset (see
    `ctd_processing.process.despike.despike_arrays`), then records/logs
    each dataset's own outcome against that shared fit -- so each output
    file is self-describing: it carries the full pooled-fit diagnostics
    that produced its despiked data, not just its own replaced count.
    The outcome is recorded on each `Dataset`, not on a channel, because
    an intermediate that is not written out never gets a channel.

    Parameters
    ----------
    datasets : Sequence[Dataset]
        The datasets, in the same order as `values`. One is mutated (via
        `Dataset.record`) only if its own replaced count is nonzero.
    variable : DerivedVariable
        The variable `values` holds.
    values : list[numpy.typing.NDArray]
        One array per dataset in `datasets`, same order.
    despike : Mapping[ChannelVariable, DespikeSettings]
        Resolved despike settings (see
        `ctd_processing.config.VariableSettings.despike`).

    Returns
    -------
    list[numpy.typing.NDArray]
        `values` unchanged if `variable` has no entry in `despike`;
        otherwise each dataset's despiked data, in the same order.
    """
    settings = despike.get(variable)
    if settings is None:
        return values
    despiked, counts, result = despike_arrays(values, settings)
    detail = describe_rejection_threshold(settings, result)
    for dataset, count in zip(datasets, counts, strict=True):
        description = f"despiked {variable.name}: {count} point(s) ({detail})"
        if count:
            dataset.record(description)
        log_verbose(logger, description)
    return despiked


def _evaluate(
    variable: DerivedVariable,
    values: Mapping[Variable, list[Any]],
    index: int,
) -> npt.NDArray[Any]:
    """Compute `variable` for one dataset from its dependencies' values.

    Parameters
    ----------
    variable : DerivedVariable
        The variable to compute.
    values : Mapping[Variable, list[Any]]
        Every already-evaluated variable's values, one per dataset. Must
        hold every one of `variable.dependencies`.
    index : int
        Which dataset's values to use.

    Returns
    -------
    numpy.typing.NDArray
        ``variable.compute`` applied to that dataset's dependency values,
        in `variable.dependencies` order.
    """
    arguments = [
        values[dependency][index] for dependency in variable.dependencies
    ]
    return variable.compute(*arguments)


def _add_channel(
    dataset: Dataset, variable: DerivedVariable, channel: Channel
) -> None:
    """Add `channel` under `variable`, overwriting any channel already there.

    Parameters
    ----------
    dataset : Dataset
        The dataset to add `channel` to. Mutated in place.
    variable : DerivedVariable
        The variable `channel` holds.
    channel : Channel
        The channel to add.
    """
    if variable in dataset.channels:
        dataset.remove_channel(variable)
        log_verbose(logger, "removed existing %r channel", variable.name)
    dataset.add_channel(variable, channel)
    log_verbose(logger, "added channel %r", variable.name)


def compute_variables(
    datasets: list[Dataset],
    outputs: Sequence[DerivedVariable],
    despike: Mapping[ChannelVariable, DespikeSettings] | None = None,
) -> list[Dataset]:
    """Compute `outputs` for every dataset, and only what they need.

    Every variable in `outputs` is computed and added to each dataset as a
    channel, overwriting any channel already present under it. Their
    dependencies are resolved through the catalog's dependency graph: a
    dependency already present in every dataset (a raw channel, a
    metadata value, or a derived channel computed earlier) is read; a
    derived dependency that is not present is computed as an intermediate
    and, unless it is itself in `outputs`, never added as a channel.
    Nothing outside `outputs`' dependencies is computed or required.

    See the module docstring for how `despike` interacts with this.

    Parameters
    ----------
    datasets : list[Dataset]
        The datasets to compute for -- one deployment's profiles, or a
        single full-deployment dataset. Each is mutated in place.
    outputs : Sequence[DerivedVariable]
        The derived variables to compute and add.
    despike : Mapping[ChannelVariable, DespikeSettings] or None, optional
        Resolved despike settings (see
        `ctd_processing.config.VariableSettings.despike`). Optional;
        defaults to ``None``, meaning nothing is despiked.

    Returns
    -------
    list[Dataset]
        `datasets` itself (not a copy).

    Raises
    ------
    ValueError
        If any dataset lacks a raw channel, metadata value (e.g.
        `latitude`, see
        `ctd_processing.process.geolocation.attach_geolocation_to_profiles`),
        or other input that a requested output needs. The message names
        the missing input and the outputs that need it.
    """
    despike = despike or {}
    outputs = tuple(dict.fromkeys(outputs))
    if not outputs or not datasets:
        return datasets

    requested = set(outputs)

    def available(variable: Variable) -> bool:
        if variable in requested:
            return False
        return all(_has(dataset, variable) for dataset in datasets)

    plan = resolve(outputs, available)
    computed = {
        variable
        for variable in plan
        if isinstance(variable, DerivedVariable) and not available(variable)
    }
    _check_inputs(
        datasets,
        [variable for variable in plan if variable not in computed],
        outputs,
        available,
    )

    values: dict[Variable, list[Any]] = {}
    for variable in plan:
        if isinstance(variable, DerivedVariable) and variable in computed:
            computed_values = [
                _evaluate(variable, values, index)
                for index in range(len(datasets))
            ]
            values[variable] = _maybe_despike(
                datasets, variable, computed_values, despike
            )
        else:
            values[variable] = [
                _read(dataset, variable) for dataset in datasets
            ]

    for output in outputs:
        for dataset, data in zip(datasets, values[output], strict=True):
            _add_channel(dataset, output, Channel(data=data))

    description = (
        "computed derived variables: "
        f"{', '.join(output.name for output in outputs)}"
    )
    for dataset in datasets:
        dataset.record(description)
    log_verbose(logger, description)
    return datasets
