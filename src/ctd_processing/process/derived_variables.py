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

A read-or-derive variable (`ctd_processing.variables.model.MaybeRawVariable`)
is read like any other channel when `sources` selects its raw component, and
computed through its derived component when `sources` selects that; either
way its channel is keyed by the `MaybeRawVariable` itself.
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
    MaybeRawVariable,
    MetadataVariable,
    RawVariable,
    Sources,
    Variable,
    owners,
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
        the channel's data array for any other kind of variable.

    Raises
    ------
    TypeError
        If `variable` is none of the known kinds of variable.
    """
    if isinstance(variable, MetadataVariable):
        return dataset.metadata[variable.name]
    if isinstance(variable, RawVariable | DerivedVariable | MaybeRawVariable):
        return dataset.channels[variable].data
    raise TypeError(f"Cannot read {variable!r}: unknown kind of variable.")


def _check_inputs(
    datasets: Sequence[Dataset],
    inputs: Sequence[Variable],
    outputs: Sequence[ChannelVariable],
    available: Callable[[Variable], bool],
    sources: Sources,
) -> None:
    """Raise if any dataset lacks a variable that must be read, not computed.

    Parameters
    ----------
    datasets : Sequence[Dataset]
        The datasets being processed.
    inputs : Sequence[Variable]
        The variables that will be read rather than computed.
    outputs : Sequence[ChannelVariable]
        The requested outputs, used to name which ones need a missing
        input.
    available : Callable[[Variable], bool]
        The availability predicate passed to `resolve`.
    sources : Sources
        The resolved sources passed to `resolve`.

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
            if variable in resolve([output], available, sources)
        ]
        if isinstance(variable, MetadataVariable):
            where = f"dataset.metadata has no {variable.name}"
        elif isinstance(variable, MaybeRawVariable):
            where = (
                f"dataset has no {variable.name} channel (it is configured "
                "to be read, not derived)"
            )
        else:
            where = f"dataset has no {variable.name} channel"
        raise ValueError(f"Cannot compute {', '.join(needing)}: {where}.")


def _maybe_despike(
    datasets: Sequence[Dataset],
    variable: ChannelVariable,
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
    variable : ChannelVariable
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


def _recipe(variable: Variable, sources: Sources) -> DerivedVariable | None:
    """Return how `variable` is computed, if it is computed at all.

    Parameters
    ----------
    variable : Variable
        Any variable.
    sources : Sources
        Resolved sources.

    Returns
    -------
    DerivedVariable or None
        `variable` itself if it is a derived variable; its derived
        component if it is a read-or-derive variable `sources` selects to
        derive; otherwise ``None`` (it is read, not computed).
    """
    if isinstance(variable, DerivedVariable):
        return variable
    if isinstance(variable, MaybeRawVariable):
        source = sources.get(variable)
        if isinstance(source, DerivedVariable):
            return source
    return None


def _evaluate(
    recipe: DerivedVariable,
    values: Mapping[Variable, list[Any]],
    index: int,
    owner_of: Mapping[Variable, MaybeRawVariable],
) -> npt.NDArray[Any]:
    """Compute `recipe` for one dataset from its dependencies' values.

    Parameters
    ----------
    recipe : DerivedVariable
        How to compute the variable (a derived variable, or a
        read-or-derive variable's derived component).
    values : Mapping[Variable, list[Any]]
        Every already-evaluated variable's values, one per dataset. Must
        hold every one of `recipe.dependencies` (a read-or-derive
        variable's component under its owner -- see `owner_of`).
    index : int
        Which dataset's values to use.
    owner_of : Mapping[Variable, MaybeRawVariable]
        Maps each read-or-derive variable's components to it (see
        `ctd_processing.variables.model.owners`): a dependency on a raw
        component is read from its owner's channel.

    Returns
    -------
    numpy.typing.NDArray
        ``recipe.compute`` applied to that dataset's dependency values,
        in `recipe.dependencies` order.
    """
    arguments = [
        values[owner_of.get(dependency, dependency)][index]
        for dependency in recipe.dependencies
    ]
    return recipe.compute(*arguments)


def _add_channel(
    dataset: Dataset, variable: ChannelVariable, channel: Channel
) -> None:
    """Add `channel` under `variable`, overwriting any channel already there.

    Parameters
    ----------
    dataset : Dataset
        The dataset to add `channel` to. Mutated in place.
    variable : ChannelVariable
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
    outputs: Sequence[DerivedVariable | MaybeRawVariable],
    despike: Mapping[ChannelVariable, DespikeSettings] | None = None,
    sources: Sources | None = None,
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
    outputs : Sequence[DerivedVariable | MaybeRawVariable]
        The variables to compute and add. A read-or-derive variable here
        must be one `sources` selects to derive.
    despike : Mapping[ChannelVariable, DespikeSettings] or None, optional
        Resolved despike settings (see
        `ctd_processing.config.VariableSettings.despike`). Optional;
        defaults to ``None``, meaning nothing is despiked.
    sources : Sources or None, optional
        Which component applies to each read-or-derive variable (see
        `ctd_processing.config.VariableSettings.sources`). Optional;
        defaults to ``None``, meaning no read-or-derive variable may be
        needed.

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
        the missing input and the outputs that need it. Also (as
        `ctd_processing.variables.model.UnsatisfiedDependency`) if an
        output needs a read-or-derive variable that `sources` neither reads
        nor derives, or if an output is a read-or-derive variable `sources`
        does not select to derive.
    """
    despike = despike or {}
    sources = sources or {}
    outputs = tuple(dict.fromkeys(outputs))
    if not outputs or not datasets:
        return datasets
    for output in outputs:
        if _recipe(output, sources) is None:
            raise ValueError(
                f"Cannot compute {output.name}: it is not configured to be "
                "derived."
            )

    requested = set(outputs)

    def available(variable: Variable) -> bool:
        if variable in requested:
            return False
        return all(_has(dataset, variable) for dataset in datasets)

    plan = resolve(outputs, available, sources)
    owner_of = owners(sources)
    recipes = {
        variable: recipe
        for variable in plan
        if (recipe := _recipe(variable, sources)) is not None
        and not available(variable)
    }
    _check_inputs(
        datasets,
        [variable for variable in plan if variable not in recipes],
        outputs,
        available,
        sources,
    )

    values: dict[Variable, list[Any]] = {}
    for variable in plan:
        recipe = recipes.get(variable)
        if recipe is not None and isinstance(
            variable, DerivedVariable | MaybeRawVariable
        ):
            computed_values = [
                _evaluate(recipe, values, index, owner_of)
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
