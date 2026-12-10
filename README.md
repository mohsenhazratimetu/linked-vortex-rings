# Linked vortex rings

A C++ pseudospectral simulation of two initially linked vortex rings. The 30-second film compares barotropic compressible Euler and Navier–Stokes runs with the same initial velocity and density. The model uses zero shear viscosity on the left and constant dynamic shear viscosity 0.055 in solver units on the right. Both panels use the same color scale for the magnitude of vorticity. [Watch the film on the project page](https://mhzrt.com/projects/linked-vortex-rings/).

At solver time 0.6, the two traced Euler cores still have unit Gauss linking. In the viscous field, a closed core line spans both original outer wings. Weaker linked lines coexist with that reconnected core. The final frames display the traced lines from that fixed snapshot. The center section of the film shows isosurfaces at the same fraction of each panel's instantaneous peak. The solver clock pauses during the transitions between those views.

## Build and run

Use a C++17 compiler and Python 3 with the packages in [render/requirements.txt](render/requirements.txt). On macOS the solver uses Apple's Accelerate framework and builds with `clang++` from the Xcode Command Line Tools. On Debian or Ubuntu the equivalent packages are `g++`, `libfftw3-dev`, and `python3-venv`.

```sh
mkdir -p build
python3 -m venv .venv
.venv/bin/python -m pip install -r render/requirements.txt

# macOS
clang++ -std=c++17 -O3 -DNDEBUG src/hopf_euler.cpp \
  -framework Accelerate -o build/hopf_euler

# Linux with FFTW3
# g++ -std=c++17 -O3 -DNDEBUG src/hopf_euler.cpp -lfftw3 -o build/hopf_euler
```

From Bash or Zsh, run both simulations from the repository root.

```sh
solver_args=(
  --compressible --case tilted-hopf --ring-center-offset 0.7 --ring-tilt 17
  --grid 64 --core-sigma 0.115 --cfl 0.55 --sound-speed 2 --density-amplitude 0
  --vorticity-vectors --material-skin --skin-sections 64 --skin-azimuths 16
  --skin-radius 0.09
)
build/hopf_euler "${solver_args[@]}" --frames 31 --end-time 2 \
  --output data/reconnection-comparison/inviscid
build/hopf_euler "${solver_args[@]}" --frames 13 --end-time 0.8 \
  --shear-viscosity 0.055 --output data/reconnection-comparison/viscous
```

## Render and verify

The solver writes grids and diagnostics under `data/reconnection-comparison/`. The [evidence manifest](data/reconnection-evidence/manifest.json) identifies the recorded instantaneous lines drawn at the opening and closing snapshots.

```sh
.venv/bin/python render/render_reconnection.py \
  --inviscid data/reconnection-comparison/inviscid \
  --viscous data/reconnection-comparison/viscous \
  --line-evidence data/reconnection-evidence/manifest.json \
  --relative-contour --iso-fraction 0.36 --azimuth=-30 --elevation 39 \
  --output linked-vortex-viscous-reconnection-smooth.mp4
```

The [topology report](analysis/reconnection-topology-validation.json) records grid and interpolation checks, linking numbers, and the fraction of sampled vorticity flux that reaches the opposite wing. At time 0.6, that fraction is about 53% in the viscous run for seeds in the stronger half of each wing's normal-vorticity range. It is zero in the matched Euler sample. The [circulation report](data/reconnection-evidence/viscous-circulation.json) independently measures flux change through material cross-sections. These observations describe the sampled fields and rings in this simulation.

```sh
for variant in inviscid viscous; do
  run_path="data/reconnection-comparison/$variant"
  .venv/bin/python analysis/trace_reconnection.py "$run_path" \
    --frames 0 3 6 8 9 10 11 12 --seed-step 0.045 --step 0.01 \
    --upsample 2 --seed-floor 0.5 --flux-only --output "build/flux-$variant"
  .venv/bin/python analysis/reconnection_half_return.py "$run_path" --frame-end 12
  .venv/bin/python analysis/reconnection_circulation.py "$run_path" \
    --json "build/circulation-$variant.json"
done
```

The initial tilted-ring geometry is adapted from equation (3.2) of Zhao & Scalo, *Helicity dynamics in reconnection events of topologically complex vortex flows* (2021). [Journal of Fluid Mechanics](https://doi.org/10.1017/jfm.2021.455).
