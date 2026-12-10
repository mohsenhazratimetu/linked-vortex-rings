#!/usr/bin/env python3
"""Render chronologically ordered excerpts of the computed material-tube surfaces."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from render_video import (
    COLORS, Camera, backdrop, dot_rows, draw_grid, draw_simulation_clock, encoder, paint_surface, rasterize,
)


class MaterialTubes:
    """Read the advected periodic surface meshes produced by the C++ solver."""

    def __init__(self, folder):
        meta = json.loads((folder / "metadata.json").read_text())
        rings = int(meta["ring_count"])
        sections = int(meta.get("skin_sections", 0))
        azimuths = int(meta.get("skin_azimuths", 0))
        if rings != 2 or sections < 3 or azimuths < 3:
            raise ValueError("A two-ring run with material skins is required. Use --material-skin in the solver.")
        self.shape = (rings, sections, azimuths, 3)
        with (folder / "diagnostics.csv").open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.times = np.array([float(row["time"]) for row in rows])
        if len(rows) < 2 or not np.all(np.isfinite(self.times)) or not np.all(np.diff(self.times) > 0):
            raise ValueError("The solver snapshots must have finite, strictly increasing times.")

        skins = [
            np.fromfile(folder / f"skin_{int(row['index']):04d}.f32", dtype="<f4").reshape(self.shape)
            for row in rows
        ]
        self.skins = np.stack(skins).astype(np.float64)
        if not np.all(np.isfinite(self.skins)):
            raise ValueError("Every material-surface vertex must be finite.")

        indices = np.arange(rings * sections * azimuths).reshape(rings, sections, azimuths)
        along = np.roll(indices, -1, axis=1)
        around = np.roll(indices, -1, axis=2)
        diagonal = np.roll(along, -1, axis=2)
        first = np.stack((indices, along, diagonal), axis=-1).reshape(-1, 3)
        second = np.stack((indices, diagonal, around), axis=-1).reshape(-1, 3)
        self.faces = np.concatenate((first, second))
        self.shells = (self.faces[:, 0] // (sections * azimuths)).astype(np.int32)
        self.colors = np.repeat(COLORS, sections * azimuths, axis=0)

    def sample(self, model_time):
        right = int(np.clip(np.searchsorted(self.times, model_time, side="right"), 1, len(self.times) - 1))
        left = right - 1
        weight = (model_time - self.times[left]) / (self.times[right] - self.times[left])
        return (1.0 - weight) * self.skins[left] + weight * self.skins[right]

    def view_samples(self, starts, window):
        """Include all sampled geometry and shot endpoints for a fixed frame."""
        for start in starts:
            yield self.sample(start)
            yield self.sample(start + window)
            yield from self.skins[(self.times > start) & (self.times < start + window)]


def normals_at(skin):
    longitudinal = np.roll(skin, -1, axis=1) - np.roll(skin, 1, axis=1)
    transverse = np.roll(skin, -1, axis=2) - np.roll(skin, 1, axis=2)
    normals = np.cross(longitudinal, transverse).reshape(-1, 3)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(norms, 1e-12)


def frame_camera(width, height, skin_samples):
    world_points = np.concatenate([sample.reshape(-1, 3) for sample in skin_samples])
    center = world_points.mean(axis=0)
    reference = Camera(width, height, center, 1.0)
    coordinates = np.column_stack((dot_rows(world_points, reference.right), dot_rows(world_points, reference.up)))
    lower = coordinates.min(axis=0)
    upper = coordinates.max(axis=0)
    midpoint = 0.5 * (lower + upper)
    center += (midpoint[0] - np.dot(center, reference.right)) * reference.right
    center += (midpoint[1] - np.dot(center, reference.up)) * reference.up
    span_x, span_y = upper - lower
    max_scale = min(0.73 * width / span_x, 0.69 * height / span_y)
    span = min(0.44 * width, 0.425 * height) / max_scale
    view = Camera(width, height, center, span)
    floor = float(np.min(world_points[:, 2]) - 0.24)
    return view, floor


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--poster", type=Path)
    parser.add_argument("--poster-time", type=float, default=6.25, help="poster time in native solver units")
    parser.add_argument("--starts", default="0,2,4,6", help="comma-separated shot starts in native solver units")
    parser.add_argument("--window", type=float, default=0.4, help="native solver-time interval shown per shot")
    parser.add_argument("--seconds-per-unit", type=float, default=15.0, help="simulation-clock seconds per solver unit")
    parser.add_argument("--seconds-per-shot", type=float, default=7.5)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=810)
    parser.add_argument("--supersample", type=float, default=1.15)
    parsed = parser.parse_args()
    if not (parsed.output or parsed.poster):
        parser.error("provide an output or poster file")
    if parsed.width < 2 or parsed.height < 2 or parsed.width % 2 or parsed.height % 2 or parsed.fps < 1:
        parser.error("frame dimensions must be positive and even, and FPS positive")
    if not all(np.isfinite(v) and v > 0 for v in (parsed.window, parsed.seconds_per_unit, parsed.seconds_per_shot)):
        parser.error("shot and clock scales must be finite and positive")
    if not np.isfinite(parsed.supersample) or parsed.supersample < 1:
        parser.error("supersample must be finite and at least 1")
    try:
        parsed.starts = np.array([float(s) for s in parsed.starts.split(",")])
    except ValueError:
        parser.error("starts must be comma-separated numbers")
    if not np.all(np.isfinite(parsed.starts)) or np.any(np.diff(parsed.starts) <= parsed.window):
        parser.error("shot starts must be increasing, with a gap after every shot")
    if round(parsed.seconds_per_shot * parsed.fps) < 2:
        parser.error("each shot must have at least two frames")
    return parsed


def main():
    settings = options()
    tubes = MaterialTubes(settings.input)
    if settings.starts[0] < tubes.times[0] - 1e-8 or settings.starts[-1] + settings.window > tubes.times[-1] + 1e-8:
        raise ValueError("The requested shots must fit inside the saved simulation interval.")
    if settings.poster and not tubes.times[0] <= settings.poster_time <= tubes.times[-1]:
        raise ValueError("Poster time must fit in the saved simulation interval.")

    width = round(settings.width * settings.supersample)
    height = round(settings.height * settings.supersample)
    camera, floor = frame_camera(width, height, tubes.view_samples(settings.starts, settings.window))
    background = np.array(draw_grid(backdrop(width, height), camera, camera.target, floor))

    def frame(time):
        skin = tubes.sample(time)
        screen = camera.project(skin.reshape(-1, 3))
        colors = paint_surface(camera, normals_at(skin), tubes.colors, screen[:, 2])
        canvas = background.copy()
        rasterize(canvas, screen, tubes.faces, tubes.shells, colors)
        image = Image.fromarray(canvas)
        if image.size != (settings.width, settings.height):
            image = image.resize((settings.width, settings.height), Image.Resampling.LANCZOS)
        return draw_simulation_clock(image, time * settings.seconds_per_unit)

    if settings.poster:
        settings.poster.parent.mkdir(parents=True, exist_ok=True)
        frame(settings.poster_time).save(settings.poster)

    if settings.output:
        settings.output.parent.mkdir(parents=True, exist_ok=True)
        process = encoder(settings)
        frames_per_shot = round(settings.seconds_per_shot * settings.fps)
        try:
            for shot, start in enumerate(settings.starts, 1):
                for moment in np.linspace(start, start + settings.window, frames_per_shot):
                    process.stdin.write(frame(moment).tobytes())
                print(f"Rendered shot {shot}/{len(settings.starts)}", flush=True)
        except BaseException:
            process.kill()
            process.wait()
            raise
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the video")


if __name__ == "__main__":
    main()
