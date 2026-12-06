"""Map variable names read back from a profile file to catalog variables.

A profile file names each variable by its catalog `name` (see
`ctd_processing.variables.catalog`). Reading one back is a boundary where
those strings are turned back into `Variable`s, shared by
`ctd_processing.process.save_netcdf.read_netcdf` and
`ctd_processing.process.save_parquet.read_parquet`.
"""

import logging
from pathlib import Path
from typing import Any

from ctd_processing.cf_attrs import CF_ATTR_KEYS
from ctd_processing.variables.catalog import VARIABLES
from ctd_processing.variables.model import (
    ChannelVariable,
    DerivedVariable,
    MaybeRawVariable,
    RawVariable,
)

logger = logging.getLogger(__name__)

__all__ = ["channel_metadata_from_attrs", "channel_variable_for_name"]


def channel_variable_for_name(name: str, path: Path) -> ChannelVariable | None:
    """Return the channel variable a file variable name refers to.

    Parameters
    ----------
    name : str
        A variable (netCDF) or column (Parquet) name read from `path`.
    path : pathlib.Path
        The file `name` was read from; used only in the warning message.

    Returns
    -------
    ChannelVariable or None
        The catalogued raw, derived or read-or-derive variable named
        `name`, or ``None`` (after logging a warning) if there is none --
        e.g. a channel written by an older version of this package that is
        no longer catalogued.
    """
    variable = VARIABLES.get(name)
    if isinstance(variable, RawVariable | DerivedVariable | MaybeRawVariable):
        return variable
    logger.warning(
        "Skipping %r in %s: not a catalogued channel variable.",
        name,
        path,
    )
    return None


def channel_metadata_from_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    """Strip the CF attributes a channel's variable supplies.

    Parameters
    ----------
    attrs : dict[str, Any]
        One variable's attributes as read back from a file, without its
        ``history`` (see `ctd_processing.cf_attrs.pop_history`).

    Returns
    -------
    dict[str, Any]
        `attrs` minus ``units``/``long_name``/``standard_name``, which come
        from the variable's catalog CF metadata rather than the channel.
    """
    return {
        key: value for key, value in attrs.items() if key not in CF_ATTR_KEYS
    }
