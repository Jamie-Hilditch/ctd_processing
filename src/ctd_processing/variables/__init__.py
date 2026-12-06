"""Typed, hashable descriptions of every physical quantity the package handles.

See `ctd_processing.variables.model` for the generic building blocks and
`ctd_processing.variables.catalog` for the concrete variables.
"""

from ctd_processing.variables.model import (
    CFMetadata,
    ChannelVariable,
    DerivedVariable,
    MaybeRawVariable,
    MetadataVariable,
    RawVariable,
    ReadableVariable,
    Sources,
    UnsatisfiedDependency,
    Variable,
    owners,
    raw_source,
    resolve,
)

__all__ = [
    "CFMetadata",
    "ChannelVariable",
    "DerivedVariable",
    "MaybeRawVariable",
    "MetadataVariable",
    "RawVariable",
    "ReadableVariable",
    "Sources",
    "UnsatisfiedDependency",
    "Variable",
    "owners",
    "raw_source",
    "resolve",
]
