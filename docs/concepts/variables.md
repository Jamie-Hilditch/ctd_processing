# Variable catalog

Every variable the package reads, computes, or writes is declared once, in
[`ctd_processing.variables.catalog`](../api/variables.md), together with its
CF metadata (`units`, `long_name`, `standard_name`) and — for a derived
variable — what it is computed from. A variable's **name** is the one used
everywhere outside the code: in `config.toml` (`read_channels`,
`[process.raw_channels.<name>]`, `[process.channels.<name>]`, `bin.channel`,
`[bin.channels.<name>]`) and as the variable name in output files. A name
in `config.toml` that is not listed here is reported with a warning and
ignored.

There are four kinds of variable:

- **Raw** variables are measured by an RBR sensor, and are the only
  channels ever read from a `.rsk` file. Channels Ruskin derived itself
  (its salinity, sea pressure, depth, …) and channels not listed here are
  never read. The file's units must be one of the catalog's accepted RBR
  spellings, or reading fails.
- **Metadata** variables are per-profile scalars (position, the
  atmospheric pressure reference) held in a dataset's metadata rather than
  as channels.
- **Derived** variables are computed via [`gsw`](https://teos-10.github.io/GSW-Python/)
  (TEOS-10) **on demand**: only the outputs enabled in
  `[process.derived_variables]`, and whatever they depend on, are computed,
  and only the inputs they need are required. An intermediate that is not
  itself enabled is computed but never written out. `sea_pressure` is always
  computed, for the whole deployment, before profiles are identified.
- **Read-or-derive** variables are either read from the `.rsk` file or
  derived, as configured per deployment: read only if they have a
  `[process.raw_channels.<name>]` table, derived only if their
  `[process.derived_variables]` flag is on, and otherwise skipped (the
  default) — never read, even if the file contains them. Declaring one
  both read and derived is an error. A value is only ever derived from a
  measured one, so the derivation's own read-or-derive input must be read.

## Raw variables

| Name | Units | `standard_name` | RBR channel |
|---|---|---|---|
| `temperature` | `degree_C` | `sea_water_temperature` | `temperature` |
| `electrical_conductivity` | `mS cm-1` | `sea_water_electrical_conductivity` | `conductivity` |
| `absolute_pressure` | `dbar` | `sea_water_pressure` | `pressure` |
| `conductivity_cell_temperature` | `degree_C` | — | `conductivity_cell_temperature` |
| `pressure_gauge_temperature` | `degree_C` | — | `pressure_gauge_temperature` |
| `bottom_pressure_recorder_pressure` | `dbar` | `sea_water_pressure_at_sea_floor` | `bpr_pressure` |
| `bottom_pressure_recorder_internal_temperature` | `degree_C` | — | `bpr_temperature` |
| `barometer_atmospheric_pressure` | `dbar` | `air_pressure` | `barometer_pressure` |
| `barometer_internal_temperature` | `degree_C` | — | `barometer_temperature` |
| `chlorophyll_fluorescence_raw_counts` | `count` | — | `chlorophyll` |
| `optical_backscatter_raw_counts` | `count` | — | `backscatter` |
| `phycoerythrin_fluorescence_raw_counts` | `count` | — | `phycoerythrin` |
| `cdom_fluorescence_raw_counts` | `count` | — | `cdom` |

## Metadata variables

| Name | Units | `standard_name` | Set by |
|---|---|---|---|
| `latitude` | `degrees_north` | `latitude` | `[process.geolocation]` |
| `longitude` | `degrees_east` | `longitude` | `[process.geolocation]` |
| `atmospheric_pressure` | `dbar` | `air_pressure` | `process.atmospheric_pressure` |

## Read-or-derive variables

| Name | Units | `standard_name` | RBR channel (read) | Derived from | `[process.derived_variables]` flag |
|---|---|---|---|---|---|
| `dissolved_oxygen_concentration` | `umol L-1` | `mole_concentration_of_dissolved_molecular_oxygen_in_sea_water` | `dissolved_o2_concentration` | `dissolved_oxygen_saturation`, `oxygen_solubility`, `density_anomaly` | `dissolved_oxygen_concentration` |
| `dissolved_oxygen_saturation` | `percent` | `fractional_saturation_of_oxygen_in_sea_water` | `dissolved_o2_saturation` | `dissolved_oxygen_concentration`, `oxygen_solubility`, `density_anomaly` | `dissolved_oxygen_saturation` |

Both oxygen variables are per unit volume, as the optode logs them.
`gsw.O2sol` gives solubility per unit mass, so the conversion multiplies
by potential density, `(density_anomaly + 1000) / 1000` kg/L (density at
0 dbar, since volumetric solubility refers to water at the surface). This
agrees with pyrsktools' Weiss (1970) and Garcia & Gordon (1992)
conversions to within about 0.1%. An optode that logs concentration has
salinity compensation applied by its firmware (salinity 35 if it has no
CTD), which is not undone.

## Derived variables

| Name | Units | `standard_name` | Computed from | `[process.derived_variables]` flag |
|---|---|---|---|---|
| `sea_pressure` | `dbar` | `sea_water_pressure_due_to_sea_water` | `absolute_pressure`, `atmospheric_pressure` | always computed |
| `z` | `m` | `height` | `sea_pressure`, `latitude` | `z` |
| `practical_salinity` | `1e-3` | `sea_water_practical_salinity` | `electrical_conductivity`, `temperature`, `sea_pressure` | `practical_salinity` |
| `absolute_salinity` | `g kg-1` | `sea_water_absolute_salinity` | `practical_salinity`, `sea_pressure`, `longitude`, `latitude` | `absolute_salinity` |
| `conservative_temperature` | `degree_C` | `sea_water_conservative_temperature` | `absolute_salinity`, `temperature`, `sea_pressure` | `conservative_temperature` |
| `density_anomaly` | `kg m-3` | `sea_water_sigma_theta` | `absolute_salinity`, `conservative_temperature` | `potential_density` |
| `potential_temperature` | `degree_C` | `sea_water_potential_temperature` | `absolute_salinity`, `temperature`, `sea_pressure` | `potential_temperature` |
| `speed_of_sound` | `m s-1` | `speed_of_sound_in_sea_water` | `absolute_salinity`, `conservative_temperature`, `sea_pressure` | `sound_speed` |
| `sea_water_density` | `kg m-3` | `sea_water_density` | `absolute_salinity`, `conservative_temperature`, `sea_pressure` | `density` |
| `spiciness` | `kg m-3` | — | `absolute_salinity`, `conservative_temperature` | `spiciness` |
| `freezing_point` | `degree_C` | — | `absolute_salinity`, `sea_pressure` | `freezing_point` |
| `thermal_expansion_coefficient` | `K-1` | — | `absolute_salinity`, `conservative_temperature`, `sea_pressure` | `thermal_expansion` |
| `haline_contraction_coefficient` | `kg g-1` | — | `absolute_salinity`, `conservative_temperature`, `sea_pressure` | `haline_contraction` |
| `oxygen_solubility` | `umol kg-1` | — | `absolute_salinity`, `conservative_temperature`, `sea_pressure`, `longitude`, `latitude` | intermediate only |
| `oxygen_per_unit_mass` | `umol kg-1` | `moles_of_oxygen_per_unit_mass_in_sea_water` | `dissolved_oxygen_concentration`, `density_anomaly` | `oxygen_per_unit_mass` |

## Adding a variable

Supporting a new sensor or derived quantity is one entry in
`ctd_processing/variables/catalog.py` — a `RawVariable` for a quantity an
RBR sensor measures, a `DerivedVariable` for one computed from others —
or a `MaybeRawVariable` for one that is read or derived as configured —
plus, for a derived variable that should be selectable as an output, a
`[process.derived_variables]` flag mapped to it in
`ctd_processing.config.DERIVED_OUTPUT_FLAGS`. Nothing else changes.
