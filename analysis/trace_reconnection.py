"""Measure connectivity of instantaneous vorticity lines in a tilted Hopf run.

The cut y=0 meets the two outer wings of the starting rings with opposite
normal vorticity. Trace their flux to subsequent intersections of this cut.
Separately, find closed vortex lines as fixed points of a Poincare return map.
"""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from numba import njit
from scipy.ndimage import maximum_filter, spline_filter
from scipy.optimize import root
from scipy.signal import resample

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify_barotropic import gauss_link


@njit(cache=True)
def cubic_weights(f):
    remaining = 1 - f
    return (remaining**3 / 6, (4 - 6 * f**2 + 3 * f**3) / 6,
            (4 - 6 * remaining**2 + 3 * remaining**3) / 6, f**3 / 6)


@njit(cache=True)
def sample(coeff, origin, dx, point):
    ix, iy, iz = (point - origin) / dx
    x, y, z = int(np.floor(ix)), int(np.floor(iy)), int(np.floor(iz))
    wx, wy, wz = cubic_weights(ix - x), cubic_weights(iy - y), cubic_weights(iz - z)
    n = coeff.shape[0]
    out = np.zeros(3)
    for a in range(4):
        za = (z + a - 1) % n
        for b in range(4):
            yb = (y + b - 1) % n
            for c in range(4):
                xc = (x + c - 1) % n
                weight = wz[a] * wy[b] * wx[c]
                for component in range(3):
                    out[component] += weight * coeff[za, yb, xc, component]
    return out


@njit(cache=True)
def direction(coeff, origin, dx, point):
    field = sample(coeff, origin, dx, point)
    return field / max(np.linalg.norm(field), 1e-30)


@njit(cache=True)
def trace(coeff, origin, dx, seed, step, floor, cap, y_cut):
    """Return the first same-sign crossing and any opposite-wing transit."""
    trajectory = np.empty((int(25 / step) + 1, 3))
    trajectory[0] = seed
    sign = np.sign(sample(coeff, origin, dx, seed)[1])
    wing = np.sign(seed[0])
    transit = False
    min_strength = np.inf
    for i in range(1, len(trajectory)):
        previous = trajectory[i - 1]
        field = sample(coeff, origin, dx, previous)
        strength = np.linalg.norm(field)
        min_strength = min(min_strength, strength)
        if strength < floor:
            return trajectory[:i], False, transit, min_strength
        d1 = field / strength
        d2 = direction(coeff, origin, dx, previous + 0.5 * step * d1)
        d3 = direction(coeff, origin, dx, previous + 0.5 * step * d2)
        d4 = direction(coeff, origin, dx, previous + step * d3)
        current = previous + step / 6 * (d1 + 2 * d2 + 2 * d3 + d4)
        if np.max(np.abs(current - seed)) > 4.5:
            return trajectory[:i], False, transit, min_strength
        trajectory[i] = current
        if i < 3 or (previous[1] - y_cut) * (current[1] - y_cut) > 0:
            continue
        signed_increment = sign * (current[1] - previous[1])
        if abs(signed_increment) < 1e-12:
            continue
        fraction = (y_cut - previous[1]) / (current[1] - previous[1])
        crossing = previous + fraction * (current - previous)
        if signed_increment < 0 and crossing[0] * wing < -cap:
            transit = True
        if signed_increment > 0 and i * step > 1.0:
            trajectory[i] = crossing
            return trajectory[:i + 1], True, transit, min_strength
    return trajectory, False, transit, min_strength


@njit(cache=True)
def sample_cut(coeff, origin, dx, x_axis, z_axis, y_cut):
    normal = np.empty((len(z_axis), len(x_axis)))
    for i, z in enumerate(z_axis):
        for j, x in enumerate(x_axis):
            normal[i, j] = sample(coeff, origin, dx, np.array([x, y_cut, z]))[1]
    return normal


def field_for_frame(run, frame, settings, upsample):
    n = settings['grid']
    raw = np.fromfile(run / f'omega_{frame:04d}.f32', dtype='<f4')
    omega = raw.reshape(n, n, n, 3).astype(np.float64)
    if not np.isfinite(omega).all():
        raise ValueError(f'Nonfinite vorticity in frame {frame}.')
    spacing = settings['spacing']
    if upsample > 1:
        for axis in range(3):
            omega = resample(omega, upsample * n, axis=axis)
        spacing /= upsample
    coefficients = np.empty_like(omega)
    for component in range(3):
        coefficients[..., component] = spline_filter(omega[..., component], mode='grid-wrap')
    return coefficients, spacing, np.linalg.norm(omega, axis=-1).max()


def closed_lines(coeff, origin, dx, normal, x_axis, z_axis, y_cut, step, floor, cap):
    absolute = abs(normal)
    peaks = np.argwhere((absolute == maximum_filter(absolute, size=5))
                        & (absolute > 0.08 * absolute.max()))
    peaks = sorted(peaks, key=lambda ij: absolute[tuple(ij)], reverse=True)
    curves = []
    for i, j in peaks[:14]:
        peak = np.array([x_axis[j], z_axis[i]])

        def result(q):
            seed = np.array([q[0], y_cut, q[1]])
            return trace(coeff, origin, dx, seed, step, floor, cap, y_cut)

        def residual(q):
            path, returned, _, _ = result(q)
            if not returned:
                return 2 * (q - peak) + 2
            return path[-1, [0, 2]] - q

        offsets = ([0., 0.], [.05, 0.], [-.05, 0.], [0., .05], [0., -.05],
                   [.05, .05], [.05, -.05], [-.05, .05], [-.05, -.05])
        for delta in offsets:
            solved = root(residual, peak + delta, tol=1e-9, options={'maxfev': 30, 'eps': 1e-8})
            path, returned, _, min_strength = result(solved.x)
            error = np.linalg.norm(path[-1] - path[0])
            if not returned or error > 1e-5 or np.linalg.norm(solved.x - peak) > 0.32:
                continue
            if any(np.min(np.linalg.norm(old[0] - path[0], axis=-1)) < 0.05 for old in curves):
                break
            curves.append((path, float(error), float(min_strength)))
            break
    return curves


def analyze_frame(run, frame, settings, args):
    coefficients, dx, peak = field_for_frame(run, frame, settings, args.upsample)
    origin = np.array(settings['origin'])
    step = args.step
    floor = peak * args.trace_floor
    x_axis = np.arange(-2.5, 2.5 + 0.01 * args.seed_step, args.seed_step)
    z_axis = np.arange(-2.0, 2.8 + 0.01 * args.seed_step, args.seed_step)
    normal = sample_cut(coefficients, origin, dx, x_axis, z_axis, args.y)
    flux = []
    for side in (() if args.closed_only else (-1, 1)):
        directional = normal * side
        wing = x_axis * side > args.cap
        wing_peak = max(float(directional[:, wing].max()), 0)
        minimum = max(args.seed_floor * wing_peak, floor)
        mask = (directional >= minimum) & wing[None, :]
        seeded = crossed = returned = 0.0
        example_path = None
        strongest = 0.0
        for i, j in np.argwhere(mask):
            seed = np.array([x_axis[j], args.y, z_axis[i]])
            trajectory, did_return, did_cross, _ = trace(
                coefficients, origin, dx, seed, step, floor, args.cap, args.y)
            weight = directional[i, j] * args.seed_step**2
            seeded += weight
            if did_cross:
                crossed += weight
                if weight > strongest:
                    strongest = weight
                    example_path = trajectory
            if did_return:
                returned += weight
        flux.append({'wing': side, 'seeded_flux': seeded, 'opposite_wing_flux': crossed,
                     'returned_flux': returned, 'seeds': int(mask.sum()), 'path': example_path})

    curves = []
    if not args.flux_only:
        for axis in args.axes:
            if axis == 'y':
                section_curves = closed_lines(coefficients, origin, dx, normal, x_axis,
                                              z_axis, args.y, step, floor, args.cap)
            else:
                permutation = [2, 0, 1] if axis == 'x' else [1, 2, 0]
                storage = [2 - component for component in reversed(permutation)]
                mapped_grid = np.ascontiguousarray(
                    coefficients.transpose(*storage, 3)[..., permutation])
                mapped_origin = origin[permutation]
                mapped_normal = sample_cut(mapped_grid, mapped_origin, dx, x_axis, z_axis, args.y)
                section_curves = closed_lines(mapped_grid, mapped_origin, dx, mapped_normal, x_axis,
                                              z_axis, args.y, step, floor, args.cap)
                inverse = np.argsort(permutation)
                section_curves = [(path[:, inverse], err, minimum)
                                  for path, err, minimum in section_curves]
            for path, error, minimum in section_curves:
                if all(np.min(np.linalg.norm(old - path[0], axis=-1)) > 0.05
                       for old, _, _ in curves):
                    curves.append((path, error, minimum))
        if args.y == 0 and args.symmetric_seeds:
            # The tilted Hopf setup is invariant under a half-turn about z.
            # Use this only to choose seeds, and integrate every candidate in the measured field.
            for path, _, _ in curves.copy():
                for point, next_point in zip(path[:-1], path[1:]):
                    if point[1] * next_point[1] > 0 or point[1] == next_point[1]:
                        continue
                    crossing = point + (next_point - point) * point[1] / (point[1] - next_point[1])
                    seed = crossing * [-1.0, -1.0, 1.0]
                    candidate, returned, _, minimum = trace(coefficients, origin, dx, seed, step,
                                                            floor, args.cap, args.y)
                    error = np.linalg.norm(candidate[-1] - candidate[0])
                    if returned and error < 1e-5 and all(
                            np.min(np.linalg.norm(old - seed, axis=-1)) > 0.05 for old, _, _ in curves):
                        curves.append((candidate, float(error), float(minimum)))
    links = []
    for i, (a, _, _) in enumerate(curves):
        for j in range(i + 1, len(curves)):
            b = curves[j][0]
            links.append({'curves': [i, j], 'gauss_link': gauss_link(a[:-1:2], b[:-1:2])})
    paths = {f'wing_{s["wing"]:+d}': s.pop('path') for s in flux}
    paths.update({f'closed_{i}': path for i, (path, _, _) in enumerate(curves)})
    curve_info = [{'seed': path[0].tolist(), 'extent_min': path.min(axis=0).tolist(),
                   'extent_max': path.max(axis=0).tolist(), 'closure_error': error,
                   'min_abs_vorticity': minimum}
                  for path, error, minimum in curves]
    return {'index': frame, 'wings': flux, 'closed_curves': curve_info, 'links': links}, paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--frames', type=int, nargs='+', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--step', type=float, default=0.018)
    parser.add_argument('--seed-step', type=float, default=0.06)
    parser.add_argument('--cap', type=float, default=1.03)
    parser.add_argument('--seed-floor', type=float, default=0.05)
    parser.add_argument('--trace-floor', type=float, default=0.005)
    parser.add_argument('--y', type=float, default=0.0)
    parser.add_argument('--upsample', type=int, default=1)
    parser.add_argument('--axes', default='y')
    parser.add_argument('--symmetric-seeds', action='store_true')
    quantity = parser.add_mutually_exclusive_group()
    quantity.add_argument('--flux-only', action='store_true')
    quantity.add_argument('--closed-only', action='store_true')
    args = parser.parse_args()
    settings = json.loads((args.run / 'metadata.json').read_text())
    with (args.run / 'diagnostics.csv').open() as handle:
        times = {int(row['index']): float(row['time']) for row in csv.DictReader(handle)}
    args.output.mkdir(parents=True, exist_ok=True)
    results = []
    for frame in args.frames:
        results_frame, paths = analyze_frame(args.run, frame, settings, args)
        results_frame['time'] = times[frame]
        results.append(results_frame)
        np.savez_compressed(args.output / f'lines_{frame:04d}.npz',
                            **{name: path for name, path in paths.items() if path is not None})
        print(json.dumps(results_frame), flush=True)
    all_settings = vars(args).copy()
    all_settings.update(run=str(args.run), output=str(args.output))
    (args.output / 'reconnection.json').write_text(json.dumps(
        {'settings': all_settings, 'frames': results}, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
