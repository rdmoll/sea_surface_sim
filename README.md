# sea-surface-sim

A Python simulator for sea surface hydrodynamics. All parameters come from a
TOML file and results are written to NetCDF4.

Three models are included:

| Model | `simulation.model` | Use it for | Method |
|---|---|---|---|
| Shallow water | `"shallow_water"` | Storm surge, wind set-up, tides and seiches, tsunami propagation, coastal currents: long waves whose wavelength is much larger than the depth | 2-D nonlinear rotating shallow-water equations, finite differences on an Arakawa C-grid, RK3/RK4 time stepping |
| Linear waves | `"linear_waves"` | Wind seas and swell of small steepness, in deep or finite depth | Phase-resolved superposition of linear (Airy) waves from a JONSWAP spectrum with directional spreading, evaluated exactly with FFTs |
| Nonlinear waves | `"nonlinear_waves"` | Steep seas in deep water, including nonlinear wave-wave interaction, sharpened crests, modulational instability and extreme (rogue) waves; finite depth is also supported | High-Order Spectral (HOS) method for the fully nonlinear potential-flow equations, pseudo-spectral FFTs, integrating-factor RK4 |

The two wave models take the same sea-state keys, so a linear and a nonlinear
run of the same sea are easy to compare. Omitting `depth` means infinitely deep
water in both.

## Installation

Requires Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[plot]"    # numpy, netCDF4 and matplotlib (for `seasim plot`)
pip install -e ".[dev]"     # adds pytest
```

## Usage

```bash
seasim check examples/storm_surge.toml   # validate a config and show time step, resolution, etc.
seasim run examples/storm_surge.toml     # run it
seasim run examples/wind_waves.toml -o waves.nc --overwrite
seasim run examples/deep_water_waves.toml  # nonlinear deep-water sea
python -m seasim run my_config.toml      # equivalent
```

`-v` / `-q` make the log more or less verbose. Configuration and stability
errors are reported in one line and exit with status 1.

From Python:

```python
from seasim import load_config, run

cfg = load_config("examples/storm_surge.toml")
cfg.wind.u10 = 25.0          # parameters can be changed before running
path = run(cfg, output_file="surge_25ms.nc", overwrite=True)
```

## Plotting results

```bash
seasim plot results/storm_surge.nc                         # default set of plots, written next to the file
seasim plot results/storm_surge.nc -t 43200 -t 172800 \
    -p 100e3,100e3 -p 300e3,100e3 -p 360e3,100e3 -o results/plots
seasim plot results/wind_waves.nc -k animation             # .mp4 if ffmpeg is installed, else .gif
seasim plot results/deep_water_waves.nc -k animation --fps 4   # slower playback
```

| Kind (`-k`) | What it shows |
|---|---|
| `map` | Sea surface elevation at the chosen times (`-t SECONDS`, nearest record; default: last), with current arrows for shallow-water runs |
| `speed` | Current speed (depth-averaged or surface orbital) at the same times |
| `timeseries` | The scalar diagnostics, one panel per quantity |
| `hovmoller` | Elevation along x against time at a fixed y (`--y METRES`, default: domain centre) |
| `points` | Elevation time series at probe locations (`-p X,Y` in metres, up to 8); also marked on the maps |
| `animation` | Elevation over the whole run (not in the default set because it is slower) |

Elevation uses a diverging blue-red scale centred on zero, with limits shared
across times so frames are comparable. Speed uses a single-hue blue scale
starting at zero. Land is gray. Other options: `--format png|pdf|svg`,
`--dpi`, `--fps` (animation frame rate; one frame per output record, default 10)
and `--show` to also open interactive windows. From Python, use
`seasim.plot.plot_results(...)`.

## Configuration

The files in [examples/](examples/) are the reference documentation: they
list every key with its unit and meaning.

- [examples/storm_surge.toml](examples/storm_surge.toml): a shallow-water storm surge on a sloping shelf
- [examples/wind_waves.toml](examples/wind_waves.toml): a JONSWAP wind sea (linear)
- [examples/deep_water_waves.toml](examples/deep_water_waves.toml): a steep JONSWAP sea in deep water (nonlinear, High-Order Spectral (HOS) method)

| Section | Used by | Contents |
|---|---|---|
| `[simulation]` (required) | all | `model`, `duration`, `title`, `start_time` |
| `[grid]` (required) | all | `nx`, `ny`, `dx`, `dy` |
| `[output]` | all | `file`, `interval`, `precision`, `compression_level`, `overwrite` |
| `[physics]` | all | `gravity`, `rho_water`; shallow water also uses `latitude` or `coriolis_f0`, `beta` |
| `[shallow_water]` | shallow water | numerics (`time_scheme`, `dt`/`cfl`), friction, viscosity, `nonlinear`, boundaries, sponge layers, `min_depth` |
| `[bathymetry]` | shallow water | `flat`, `slope`, `seamount` (or island), or `file` (`.npy`/`.csv`/`.txt` of shape `(ny, nx)`) |
| `[initial_condition]` | shallow water | `rest`, `gaussian` hump, or `seiche` mode |
| `[wind]` | shallow water | uniform 10 m wind (`u10`, `v10`), drag coefficient, spin-up `ramp_time` |
| `[linear_waves]` | linear waves | sea state: `spectrum` (`jonswap` or `regular`), `hs` or `amplitude`, `tp`, `gamma`, `direction`, `spreading`, `depth` (omit for deep water), `seed` |
| `[nonlinear_waves]` | nonlinear waves | the same sea-state keys, plus `order` (HOS order M), `dt`, `ramp_time`, `dealias_fraction` |

Rules:
- Units are SI. Unknown sections and keys are errors, so a typo fails loudly instead of being ignored.
- `duration` must be a whole multiple of `output.interval`.
- Relative paths in the config are resolved against the config file's directory.
- The output file is not overwritten unless `overwrite = true` or `--overwrite` is given.

### Choosing a sea state from the WMO sea state code

The World Meteorological Organization sea state code (WMO code table 3700)
classifies the sea by significant wave height only, which corresponds to `hs`
in `[linear_waves]` and `[nonlinear_waves]`:

| WMO code | Description | Significant wave height (`hs`) |
|---|---|---|
| 0 | Calm (glassy) | 0 m |
| 1 | Calm (rippled) | 0 – 0.1 m |
| 2 | Smooth (wavelets) | 0.1 – 0.5 m |
| 3 | Slight | 0.5 – 1.25 m |
| 4 | Moderate | 1.25 – 2.5 m |
| 5 | Rough | 2.5 – 4 m |
| 6 | Very rough | 4 – 6 m |
| 7 | High | 6 – 9 m |
| 8 | Very high | 9 – 14 m |
| 9 | Phenomenal | over 14 m |

The code says nothing about the other sea-state keys, so choose them separately:
- **`tp`:** for a fully developed wind sea, Tp ≈ 5 √Hs (Hs in m, Tp in s). A shorter period gives a younger, steeper sea.
- **`gamma`:** 3.3 suits a growing wind sea; 1.0 (Pierson-Moskowitz) suits a fully developed one.
- **`spreading`, `direction`:** how short- or long-crested the waves are and where they travel.

For example, `hs = 5.0` with `tp = 10.0` (as in `examples/deep_water_waves.toml`) is code 6, a fairly young very rough sea.

For `nonlinear_waves`, steepness limits stability rather than the code itself. The steepness is roughly kₚ·Hs/2, where kₚ is the peak wavenumber (≈ 4π²/(g Tp²) in deep water). Values around 0.1 run well. High codes with short periods approach breaking, and the run then stops with an error.

## Output format: NetCDF4

Results go to NetCDF4 rather than hand-structured HDF5. The data are gridded
fields on shared `x`, `y` and `time` axes, and NetCDF describes these natively:
dimensions, coordinate variables, units and CF metadata. That makes the files
readable directly by xarray, ncview, Panoply, CDO, ParaView and QGIS. NetCDF4
files are HDF5 files internally, so they can still be opened with `h5py` and
they keep HDF5's chunking and zlib compression.

File contents:

| Variable | Dimensions | Notes |
|---|---|---|
| `time` | `(time)` | seconds since `simulation.start_time`; unlimited dimension |
| `x`, `y` | `(x)`, `(y)` | cell-centre coordinates [m] |
| `eta` | `(time, y, x)` | surface elevation above still water [m] |
| `u`, `v` | `(time, y, x)` | velocities [m/s]: depth-averaged (shallow water) or at the sea surface (wave models), at cell centres |
| `w` | `(time, y, x)` | surface vertical velocity, wave models only |
| `depth`, `land_mask` | `(y, x)` | shallow water only; land cells are missing values in `eta`, `u`, `v` |
| `volume_anomaly`, `energy`, `eta_min`, `eta_max`, `speed_max` | `(time)` | shallow-water diagnostics |
| `eta_min`, `eta_max`, `hs_estimate` | `(time)` | wave-model diagnostics |
| `energy_density` | `(time)` | nonlinear waves: mean wave energy per unit area [J/m²] |

The global attribute `configuration_toml` holds the complete input file, so
every result can be reproduced. Each record is flushed as soon as it is
written, so an interrupted run leaves a valid file.

Reading results:

```python
import xarray as xr          # pip install xarray
ds = xr.open_dataset("results/storm_surge.nc")
ds.eta.isel(time=-1).plot()
ds.eta.sel(y=100e3, method="nearest").plot(x="x", y="time")
```

## Numerical methods and limits

The full equations solved by each model, with the spectrum, forcing, boundary conditions and numerical schemes, are written out in [docs/governing_equations.md](docs/governing_equations.md).

**Shallow water** (`src/seasim/models/shallow_water.py`)
- Grid and conservation: C-grid with flux-form continuity, so volume is conserved to round-off.
- Time step: chosen automatically from the gravity-wave CFL condition, viscosity and damping rates. It is then adjusted so outputs fall exactly on the output interval.
- Forcing and dissipation: Coriolis on an f- or beta-plane, quadratic and linear bottom drag, Laplacian viscosity, and a uniform wind stress `rho_air * Cd * |U10| * U10`.
- Boundaries: each axis is `wall` (no normal flow, free slip) or `periodic`. Cells shallower than `min_depth` are land, which gives coastlines and islands of any shape. Sponge layers on chosen wall sides absorb outgoing waves and approximate open boundaries.
- Limitations:
  - No wetting or drying: the run stops with an error if the water depth reaches zero.
  - The wind is uniform in space and steady after its ramp-up.
  - There is no tidal or open-boundary forcing.
  - Advection uses centred differences, so strongly nonlinear flows need some `viscosity`.

**Linear waves** (`src/seasim/models/linear_waves.py`)
- Waves are linear with uniform depth on a doubly periodic domain, so there is no breaking, no wave-wave interaction, no refraction and no growth by wind.
- Every output time is computed exactly, so there is no accumulating time-stepping error.
- `seasim check` reports how much of the requested `Hs` the grid resolves. It warns when the grid cuts off a significant part of the spectrum.

**Nonlinear waves** (`src/seasim/models/nonlinear_waves.py`)
- Equations: the fully nonlinear potential-flow free-surface equations (Zakharov form), written for the surface elevation and the velocity potential at the surface.
- Vertical velocity at the surface comes from the High-Order Spectral (HOS) expansion (West et al. 1987; Dommermuth & Yue 1987), truncated consistently at order `order`:
  - `order = 1` reproduces linear theory exactly;
  - `order = 3` (the default) includes four-wave interactions, which drive modulational instability and rogue-wave formation;
  - higher orders improve accuracy for steeper waves but cost more.
- Depth: omit `depth` for infinitely deep water, or give a finite depth.
- De-aliasing: only wavenumbers below `dealias_fraction` of the Nyquist wavenumber are kept (default `2/(order+1)`). The shortest wave represented is therefore `2 dx / dealias_fraction`.
- Time stepping: integrating-factor RK4. The linear part is integrated exactly, so the default time step of `tp / 32` is set by accuracy, not stability.
- Starting state: a linear sea state, with the nonlinear terms switched on over `ramp_time` to avoid start-up transients. For a regular wave in deep water, the run starts from the third-order Stokes solution instead.
- Limitations:
  - Waves cannot break: if the sea gets too steep, the solution blows up and the run stops with an error.
  - Depth is uniform and the domain is periodic.
  - There is no wind input or dissipation.

## Tests

```bash
pytest
```

The tests check the physics against analytic results:
- still water over uneven bathymetry stays exactly at rest;
- volume is conserved with walls, islands and rotation;
- the period of a standing gravity wave matches the dispersion relation;
- the slope from steady wind setup equals `tau / (rho g h)`;
- sponge layers absorb waves;
- the generated wave field has the requested `Hs` and direction, and `w = d(eta)/dt`;
- HOS at `order = 1` matches linear theory to round-off, in deep and finite depth;
- an HOS Stokes wave keeps its shape and travels at the nonlinear phase speed `sqrt(g/k) (1 + (ka)^2/2)`, which linear theory misses;
- HOS conserves energy in a random sea, and the sea develops positive skewness (crests higher than troughs are deep).

They also cover config validation, the NetCDF output and plotting.

## Project layout

```
examples/                 example TOML configurations
src/seasim/
  config.py               TOML loading and validation (dataclasses)
  domain.py               grid coordinates, bathymetry, initial conditions
  models/shallow_water.py shallow-water solver
  models/linear_waves.py  linear spectral wave model
  models/nonlinear_waves.py  nonlinear HOS wave model
  spectrum.py             JONSWAP, directional spreading, dispersion, random sea states
  output.py               NetCDF4 writer
  plot.py                 plots of result files (`seasim plot`)
  runner.py               runs a model and writes the output
  cli.py                  `seasim` command
tests/
```
