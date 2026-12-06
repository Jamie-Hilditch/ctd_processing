# The processing pipeline

This page walks through what happens internally when `process`, `bin`, and
`concatenate` run, tying the CLI commands to the modules that implement
them. For the configuration options mentioned below, see
[Configuration](../configuration.md); for full API details, see the
[API reference](../api/config.md).

## `Dataset` and `Channel`

Internally, one deployment (or profile) is represented by a
[`Dataset`](../api/process.md) — a time-indexed collection of
[`Channel`](../api/process.md) objects, each holding one variable's data,
metadata, and processing history. Every step below reads from and writes to
a `Dataset`, and every mutating operation (`record`, `add_channel`,
`remove_channel`) appends to that channel's history — visible later as CF
global/variable attributes on written output.

## `process`: deployment → profiles

[`process_deployment_files`](../api/process.md) is the entry point
`ctd-processing process` dispatches to. It copies each `.rsk` deployment
into a private temporary directory (so later steps can safely run
write-capable `pyrsktools.RSK` methods against the copy) and processes
deployments concurrently via a thread pool, since copying is I/O-bound.

Each deployment then runs through
[`process_deployment`](../api/process.md):

1. **Open** — [`process_deployment`](../api/process.md) opens the `.rsk`
   file read-only via `pyrsktools.RSK`, which reads only metadata
   (`instrument`, `deployment`, `epoch`, `channels`) -- not yet any data
   rows.
2. **Resolve settings** — while the file is still open, the instrument's
   serial number (`rsk.instrument.serialID`) and the deployment's filename
   stem resolve the effective [`ProcessSettings`](../api/config.md) for
   this specific deployment, applying any matching
   `[instruments.*]`/`[deployments.*]` overrides (see
   [Configuration → per-instrument and per-deployment overrides](../configuration.md#per-instrument-and-per-deployment-overrides)).
3. **Read data** — `rsk.readdata` actually reads the data, bounded by
   `start_time`/`end_time` if set -- excluding samples outside that
   window from ever being read into memory at all, before the connection
   is closed. This is how a redeployed instrument's leftover data from a
   previous deployment gets excluded (see
   [Configuration → `[process]`](../configuration.md#process)).
4. **Build** — [`build_dataset`](../api/process.md) constructs a `Dataset`
   from the read `RSK`, mapping each RBR channel to its catalogued raw
   variable (see [the variable catalog](variables.md)), restricted to
   `read_channels` if set. Channels that are not catalogued raw variables —
   including everything Ruskin derived itself — are skipped, as is a
   read-or-derive variable (dissolved oxygen) not declared raw in
   `[process.raw_channels]`. A channel whose units don't match the catalog
   is an error.
5. **Raw channel corrections and despiking** —
   [`process_raw_channels`](../api/process.md) applies `remove_holds`,
   `shift`, and `offset` per `[process.raw_channels.<name>]`, then despikes
   any channel enabled in `[process.channels.<name>]`.
6. **Sea pressure** — `atmospheric_pressure` is recorded in the
   dataset's metadata, and [`compute_variables`](../api/process.md)
   computes `sea_pressure` from `absolute_pressure` minus it, for the whole
   deployment.
7. **Profile identification** —
   [`find_profiles`](../api/process.md) identifies turnaround cycles from
   `sea_pressure` via `profinder` (both the downcast and upcast of every
   cycle, regardless of `direction`), and
   [`resolve_cast_slices`](../api/process.md) selects the cast(s)
   `[process.profiles].direction` configures to be written out — never
   including the dwell between a cycle's downcast and upcast.
8. **CT lag** — if `[process.ct_lag].enabled`,
   [`process_ct_lag`](../api/process.md) grid-searches a single
   conductivity/temperature sample shift for the whole deployment,
   evaluated only over the resolved cast slices, to minimize salinity
   spiking.
9. **Per-profile processing** — every resolved cast is extracted
   (`Dataset.subset`) into its own profile `Dataset`, then all of them are
   processed together, not one at a time:
      - [`attach_geolocation_to_profiles`](../api/process.md) attaches
        each profile's canonical start/end time and a
        `latitude`/`longitude` position, per `[process.geolocation]`.
      - [`compute_variables`](../api/process.md) computes the
        outputs enabled in `[process.derived_variables]` via `gsw` — and
        only those outputs and what they depend on, reusing channels
        already present such as `sea_pressure` — one quantity at a time
        across every profile in the deployment, despiking any newly
        derived variable that's enabled for it immediately after it's
        computed and before anything downstream uses it — pooling the rejection-threshold fit
        across every profile in the deployment for a more stable fit (see
        [Despiking](despiking.md)), which is why this runs on the whole
        list of profiles at once rather than profile-by-profile.
10. **Save** — [`save_profile`](../api/process.md) writes each processed
    profile to `paths.profiles_directory`, in `profile_format` (`"parquet"`
    or `"netcdf"`; see [`save_parquet`](../api/process.md) /
    [`save_netcdf`](../api/process.md)).

## `bin`: profiles → one deployment dataset

[`bin_deployment`](../api/bin.md) is the entry point `ctd-processing bin`
dispatches to, given every profile `Dataset` for one deployment (loaded
back via [`load_profile`](../api/process.md)):

1. Profiles are sorted by their canonical start time.
2. [`compute_bin_edges`](../api/bin.md) computes a common grid from
   `[bin].channel`/`step`/`first`/`last` and every profile's data.
3. [`bin_profile`](../api/bin.md) bins each profile onto those edges,
   averaging every other channel within each bin.
4. [`combine_binned_profiles`](../api/bin.md) stacks the binned profiles
   along a new `profile` dimension into one combined `xarray.Dataset`.
5. [`save_binned_dataset`](../api/bin.md) writes the result to
   `paths.binned_directory`, in `[bin].output_format` (`"netcdf"` or
   `"zarr"`).

## `concatenate`: deployments → one dataset

[`concatenate_deployments`](../api/misc.md) merges every deployment's
binned dataset (loaded via
[`load_binned_dataset`](../api/bin.md)) into one, dropping any profile
sharing an exact `time` with another and sorting the result ascending —
then writes it as a single CF netCDF file to `paths.concatenated_file`.

## CF conventions and TEOS-10

Every written dataset — profile-level or binned — carries CF-compliant
`standard_name`/`long_name`/`units` attributes, assembled by
[`cf_attrs`](../api/misc.md) from each channel's metadata and processing
history. Oceanographic quantities are computed via
[`gsw`](https://teos-10.github.io/GSW-Python/), in line with the
[TEOS-10](https://www.teos-10.org/) standard, so downstream tools that
expect practical/absolute salinity, conservative temperature, and related
quantities receive values computed the same way the wider oceanographic
community does.
