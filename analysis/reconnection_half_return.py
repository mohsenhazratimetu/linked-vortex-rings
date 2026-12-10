"""Find symmetric closed vortex lines joining the two outer wings.

The tilted Hopf initial data have a half-turn symmetry about z. A closed
outer line can meet y=0 at (x, 0, z) and (-x, 0, z). Use that symmetry
to seed the search, then verify the entire orbit with the full return map.
A failed local search does not exclude other families of closed lines.
"""

import argparse
import json
from pathlib import Path

from numba import njit
import numpy as np
from scipy.optimize import root

from trace_reconnection import direction, field_for_frame, sample, trace


GUESS_OFFSETS = (
    (0.00, 0.00), (0.035, 0.00), (-0.035, 0.00), (0.00, 0.035), (0.00, -0.035),
    (0.06, 0.06), (-0.06, 0.06), (0.09, 0.00), (-0.09, 0.00), (0.12, 0.03),
    (-0.12, 0.03), (0.04, 0.12), (0.04, -0.12), (0.02, -0.18), (0.16, 0.05),
    (-0.16, 0.05), (0.20, 0.00), (-0.20, 0.00), (0.15, -0.20), (-0.15, 0.20),
    (0.20, 0.18), (-0.20, -0.18), (0.25, -0.05), (0.20, -0.25), (-0.20, -0.25),
)
OPPOSITE_WING = 0.7
OUTER_EXTENT = 1.1


@njit(cache=True)
def opposite_crossing(coefficients, origin, spacing, seed, step, floor):
    point = seed.copy()
    side = np.sign(seed[0])
    normal_sign = np.sign(sample(coefficients, origin, spacing, seed)[1])
    for step_index in range(1, int(12 / step) + 1):
        field = sample(coefficients, origin, spacing, point)
        norm = np.linalg.norm(field)
        if norm < floor:
            break
        k1 = field / norm
        k2 = direction(coefficients, origin, spacing, point + 0.5 * step * k1)
        k3 = direction(coefficients, origin, spacing, point + 0.5 * step * k2)
        k4 = direction(coefficients, origin, spacing, point + step * k3)
        next_point = point + step / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        dy = next_point[1] - point[1]
        if step_index > 3 and point[1] * next_point[1] <= 0 and normal_sign * dy < -1e-9:
            crossing = point - (point[1] / dy) * (next_point - point)
            if crossing[0] * side < -OPPOSITE_WING:
                return crossing, True
        point = next_point
    return point, False


def spanning_orbit(coefficients, origin, spacing, step, peak, previous):
    floor = peak * 0.007

    def as_seed(point):
        return np.array([point[0], 0.0, point[1]])

    def half_return(point):
        crossing, reached = opposite_crossing(
            coefficients, origin, spacing, as_seed(point), step, floor)
        if reached:
            return crossing[[0, 2]] - np.array([-point[0], point[1]])
        return np.where(point >= 0, 2.0, -2.0)

    def full_trace(point):
        return trace(coefficients, origin, spacing, as_seed(point), step,
                     floor, OPPOSITE_WING, 0.0)

    def full_return(point):
        path, returned, crossed, _ = full_trace(point)
        if returned and crossed:
            return path[-1, [0, 2]] - point
        return np.where(point >= 0, 2.0, -2.0)

    roots = []
    for offset in GUESS_OFFSETS:
        half = root(half_return, previous + offset, tol=1e-9,
                    options={"maxfev": 32, "eps": 1e-8})
        if np.linalg.norm(half_return(half.x)) >= 1e-5 or abs(half.x[0]) <= OUTER_EXTENT:
            continue

        full = root(full_return, half.x, tol=1e-10, options={"maxfev": 35, "eps": 1e-8})
        path, returned, crossed, min_strength = full_trace(full.x)
        closure = np.linalg.norm(path[0] - path[-1])
        if (returned and crossed and closure < 1e-6
                and path[:, 0].min() < -OUTER_EXTENT and path[:, 0].max() > OUTER_EXTENT):
            roots.append((min_strength, full.x, closure, path))
            if len(roots) >= 3:
                break
    return max(roots, key=lambda result: result[0]) if roots else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--frame-start", default=0, type=int)
    parser.add_argument("--frame-end", default=None, type=int,
                        help="last included frame index; defaults to the run's final frame")
    parser.add_argument("--upsample", default=2, type=int)
    parser.add_argument("--step", default=0.016, type=float)
    parser.add_argument("--seed", nargs=2, type=float, default=(-1.38, 0.30),
                        metavar=("X", "Z"))
    parser.add_argument("--output", type=Path, help="optional directory for traced paths")
    args = parser.parse_args()

    settings = json.loads((args.run / "metadata.json").read_text())
    origin = np.asarray(settings["origin"], dtype=float)
    last = settings["frames"] - 1 if args.frame_end is None else args.frame_end
    if not 0 <= args.frame_start <= last < settings["frames"]:
        parser.error("frame range must lie within the run")
    if args.upsample < 1 or args.step <= 0:
        parser.error("upsampling and the integration step must be positive")
    if args.output is not None:
        args.output.mkdir(parents=True, exist_ok=True)

    previous = np.asarray(args.seed, dtype=float)
    for frame in range(args.frame_start, last + 1):
        coefficients, spacing, peak = field_for_frame(args.run, frame, settings, args.upsample)
        orbit = spanning_orbit(coefficients, origin, spacing, args.step, peak, previous)
        result = {"index": frame, "time": frame * settings["end_time"] / (settings["frames"] - 1),
                  "closed_spanning_orbit": orbit is not None}
        if orbit is not None:
            minimum, previous, closure, path = orbit
            result.update(seed=[previous[0], 0.0, previous[1]],
                          min_abs_vorticity=float(minimum), min_fraction_of_peak=float(minimum / peak),
                          closure_error=float(closure), extent_min=path.min(axis=0).tolist(),
                          extent_max=path.max(axis=0).tolist())
            if args.output is not None:
                np.save(args.output / f"outer_{frame:04d}.npy", path)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
