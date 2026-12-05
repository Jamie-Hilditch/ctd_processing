"""Typed, hashable descriptions of every physical quantity the package handles.

See `ctd_processing.variables.model` for the generic building blocks and
`ctd_processing.variables.catalog` for the concrete variables.
"""

from ctd_processing.variables.model import (
    CFMetadata,
    ChannelVariable,
    DerivedVariable,
    MetadataVariable,
    RawVariable,
    Variable,
    resolve,
)

__all__ = [
    "CFMetadata",
    "ChannelVariable",
    "DerivedVariable",
    "MetadataVariable",
    "RawVariable",
    "Variable",
    "resolve",
]
