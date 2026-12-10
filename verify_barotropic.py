"""Check the linked barotropic run using only Python and NumPy."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_csv(path):
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def solid_angle(a, b, c):
    na, nb, nc = (np.linalg.norm(v, axis=-1) for v in (a, b, c))
    dot = lambda u, v: np.einsum('...i,...i->...', u, v)
    numerator = dot(a, np.cross(b, c))
    denominator = na * nb * nc + dot(a, b) * nc + dot(b, c) * na + dot(c, a) * nb
    return 2 * np.arctan2(numerator, denominator)


def gauss_link(curve_a, curve_b):
    next_a = np.roll(curve_a, -1, axis=0)
    next_b = np.roll(curve_b, -1, axis=0)
    a = curve_a[:, None, :] - curve_b[None, :, :]
    b = next_a[:, None, :] - curve_b[None, :, :]
    c = next_a[:, None, :] - next_b[None, :, :]
    d = curve_a[:, None, :] - next_b[None, :, :]
    return float(-np.sum(solid_angle(a, b, c) + solid_angle(a, c, d)) / (4 * np.pi))


def values(rows, column):
    result = np.array([float(row[column]) for row in rows])
    if not np.isfinite(result).all():
        raise ValueError(f'Nonfinite value in {column}.')
    return result


def vector(rows, prefix):
    return np.column_stack([values(rows, f'{prefix}_{axis}') for axis in 'xyz'])


def relative_drift(series):
    return float(np.max(np.abs(series - series[0])) / abs(series[0]))


def bounds(series):
    return [float(np.min(series)), float(np.max(series))]


def verify(path):
    metadata = json.loads((path / 'metadata.json').read_text())
    rows = read_csv(path / 'diagnostics.csv')
    n = metadata['grid']
    points = metadata['marker_points']
    frames = values(rows, 'index').astype(int)
    time = values(rows, 'time')
    if not np.array_equal(frames, np.arange(metadata['frames'])) or not np.all(np.diff(time) > 0):
        raise ValueError('Frame indices or times do not match a complete run.')
    if metadata['ring_count'] != 2:
        raise ValueError('The linking check expects exactly two rings.')

    links, density_min, density_max, mass = [], [], [], []
    centers = np.empty((len(frames), 2, points, 3))
    for frame in frames:
        center = np.fromfile(path / f'centers_{frame:04}.f32', dtype='<f4').reshape(2, points, 3)
        rho = np.fromfile(path / f'density_{frame:04}.f32', dtype='<f4').reshape(n, n, n)
        if not np.isfinite(center).all() or not np.isfinite(rho).all() or np.min(rho) <= 0:
            raise ValueError(f'Invalid centers or nonpositive density in frame {frame}.')
        centers[frame] = center
        links.append(gauss_link(*centers[frame]))
        density_min.append(float(np.min(rho)))
        density_max.append(float(np.max(rho)))
        mass.append(float(np.mean(rho, dtype=np.float64) * metadata['box_length']**3))
    if not np.allclose(links, links[0], rtol=0, atol=1e-8) or not np.isclose(abs(links[0]), 1):
        raise ValueError('Polygonal centerlines must retain a unit Gauss link.')
    assert np.allclose(mass, values(rows, 'mass'), rtol=1e-6, atol=0)
    assert np.allclose(density_min, values(rows, 'density_min'), rtol=1e-6, atol=0)
    assert np.allclose(density_max, values(rows, 'density_max'), rtol=1e-6, atol=0)

    probes = read_csv(path / 'cauchy_probes.csv')
    probe_frames = values(probes, 'index').astype(int)
    if not np.array_equal(np.bincount(probe_frames), np.full(len(frames), metadata['cauchy_probe_count'])):
        raise ValueError('Frame probes do not match the declared probe count.')
    density = values(probes, 'density')
    if np.min(density) <= 0:
        raise ValueError('A probe reported nonpositive density.')
    measured = vector(probes, 'omega') / density[:, None]
    predicted = vector(probes, 'cauchy')
    assert np.allclose(measured, vector(probes, 'q'), rtol=1e-13, atol=1e-13)
    q_norm = np.linalg.norm(measured, axis=-1)
    residual = np.linalg.norm(measured - predicted, axis=-1) / q_norm
    assert np.allclose(residual, values(probes, 'relative_error'), rtol=1e-9, atol=1e-13)
    probe_rings = values(probes, 'ring').astype(int)
    probe_centers = values(probes, 'center_index').astype(int)
    assert np.allclose(centers[probe_frames, probe_rings, probe_centers],
                       np.column_stack([values(probes, axis) for axis in 'xyz']), atol=5e-7, rtol=0)
    tangent = (centers[probe_frames, probe_rings, (probe_centers + 1) % points]
               - centers[probe_frames, probe_rings, (probe_centers - 1) % points])
    cos = np.sum(measured * tangent, axis=-1) / (q_norm * np.linalg.norm(tangent, axis=-1))
    tangent_angle = np.rad2deg(np.arccos(np.clip(np.abs(cos), 0, 1)))
    probes_ids = values(probes, 'probe').astype(int)
    initial_norm = np.empty(metadata['cauchy_probe_count'])
    initial_norm[probes_ids[probe_frames == 0]] = q_norm[probe_frames == 0]
    final = probe_frames == frames[-1]
    final_q_change = q_norm[final] / initial_norm[probes_ids[final]] - 1
    return {
        'grid': n,
        'stored_snapshots': len(frames),
        'solver_time_interval': bounds(time),
        'gauss_link_bounds': bounds(links),
        'density_global_bounds': [min(density_min), max(density_max)],
        'density_probe_bounds': bounds(density),
        'peak_mach_number': float(np.max(values(rows, 'max_mach'))),
        'max_relative_mass_drift': relative_drift(np.asarray(mass)),
        'max_relative_total_energy_drift': relative_drift(values(rows, 'total_energy')),
        'max_relative_perturbation_energy_drift': relative_drift(values(rows, 'perturbation_energy')),
        'max_solver_high_mode_fraction': float(np.max(values(rows, 'high_mode_fraction'))),
        'cauchy_relative_residual_median_p95_max': np.percentile(residual, [50, 95, 100]).tolist(),
        'q_angle_to_material_centerline_tangent_deg_median_p95_max': np.percentile(tangent_angle, [50, 95, 100]).tolist(),
        'material_probe_q_magnitude_final_relative_change_bounds': bounds(final_q_change),
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--json', type=Path)
    args = parser.parse_args()
    result = verify(args.run)
    report = json.dumps(result, indent=2, allow_nan=False) + '\n'
    print(report, end='')
    if args.json:
        args.json.write_text(report)
