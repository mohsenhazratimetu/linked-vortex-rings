"""Measure vorticity flux through material cross-sections of the two initial tubes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.fft import fftn, fftfreq, ifftn
from scipy.interpolate import CubicSpline
from scipy.ndimage import map_coordinates


def solenoidal_velocity(omega, spacing):
    """The gradient and constant parts of velocity have zero closed-loop circulation."""
    wave = 2 * np.pi * fftfreq(omega.shape[0], d=spacing)
    kz, ky, kx = np.meshgrid(wave, wave, wave, indexing="ij", sparse=True)
    omega_x, omega_y, omega_z = np.moveaxis(fftn(omega, axes=(0, 1, 2)), -1, 0)
    wave_square = kx**2 + ky**2 + kz**2
    wave_square[0, 0, 0] = 1
    return tuple(
        ifftn(1j * component / wave_square).real
        for component in (ky * omega_z - kz * omega_y,
                          kz * omega_x - kx * omega_z,
                          kx * omega_y - ky * omega_x)
    )


def circulation(velocity, loops, origin, spacing):
    """Integrate u·dx along the material boundaries of the disks using Stokes' theorem."""
    count = loops.shape[-2]
    closed = np.concatenate([loops, loops[..., :1, :]], axis=-2)
    interpolant = CubicSpline(np.arange(count + 1), closed, axis=-2, bc_type="periodic")
    samples = count * 8
    t = np.arange(samples) * (count / samples)
    xyz = interpolant(t)
    tangents = interpolant(t, 1)
    index = ((xyz - origin) / spacing)[..., ::-1]
    coordinates = np.moveaxis(index, -1, 0)
    sampled = np.stack([
        map_coordinates(component, coordinates, order=3, mode="grid-wrap")
        for component in velocity
    ], axis=-1)
    return np.sum(np.einsum("...i,...i->...", sampled, tangents), axis=-1) * count / samples


def analyze(run):
    metadata = json.loads((run / "metadata.json").read_text())
    n = metadata["grid"]
    spacing = metadata["spacing"]
    origin = np.array(metadata["origin"])
    with (run / "diagnostics.csv").open(newline="") as handle:
        frames = list(csv.DictReader(handle))
    sections = metadata["skin_sections"]
    azimuths = metadata["skin_azimuths"]
    flux = []
    for row in frames:
        frame = int(row["index"])
        omega = np.fromfile(run / f"omega_{frame:04}.f32", "<f4").reshape(n, n, n, 3)
        loops = np.fromfile(run / f"skin_{frame:04}.f32", "<f4").reshape(2, sections, azimuths, 3)
        velocity = solenoidal_velocity(omega, spacing)
        flux.append(circulation(velocity, loops, origin, spacing))
    flux = np.asarray(flux)
    change = flux - flux[0]
    result = {
        "grid": n,
        "shear_viscosity": metadata.get("shear_viscosity", 0),
        "solver_times": [float(row["time"]) for row in frames],
        "material_disk_radius_initial": metadata["skin_radius"],
        "material_disk_sections_per_ring": sections,
        "mean_flux_per_ring_by_frame": flux.mean(axis=2).tolist(),
        "flux_change_abs_percentiles_50_95_100": np.percentile(abs(change), [50, 95, 100], axis=(1, 2)).T.tolist(),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    report = json.dumps(analyze(args.run), indent=2, allow_nan=False) + "\n"
    if args.json:
        args.json.write_text(report)
    else:
        print(report, end="")
