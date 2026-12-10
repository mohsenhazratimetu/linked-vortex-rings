#!/usr/bin/env python3
"""Visualize linked material tubes and density from a barotropic C++ Euler run."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import map_coordinates

from render_jumps import MaterialTubes, frame_camera, normals_at
from render_video import (
    backdrop, clock_font, draw_grid, draw_simulation_clock, encoder, paint_surface, rasterize,
)


DENSITY_PALETTE = np.array([
    [47, 124, 173], [27, 40, 57], [221, 170, 105],
], dtype=np.float64)


class BarotropicSnapshots(MaterialTubes):
    """Match material-surface snapshots with computed density and |curl u|/rho."""

    def __init__(self, folder, *, with_vorticity=False):
        super().__init__(folder)
        metadata = json.loads((folder / "metadata.json").read_text())
        grid = int(metadata["grid"])
        origin = np.array(metadata["origin"], dtype=np.float64)
        spacing = float(metadata["spacing"])
        if origin.shape != (3,) or spacing <= 0:
            raise ValueError("The density field needs a valid Cartesian grid.")
        self.z_index = int(np.clip(round(-origin[2] / spacing), 0, grid - 1))
        self.z_coordinate = origin[2] + self.z_index * spacing
        with (folder / "diagnostics.csv").open(newline="") as stream:
            indices = [int(row["index"]) for row in csv.DictReader(stream)]
        self.density_slices = []
        self.specific_vorticity = []
        vorticity = []
        for frame, index in enumerate(indices):
            density = self.load_field(folder / f"density_{index:04d}.f32", grid)
            magnitude = self.load_field(folder / f"q_{index:04d}.f32", grid)
            if np.min(density) <= 0 or np.min(magnitude) < 0:
                raise ValueError("Density must be positive and specific vorticity nonnegative.")
            self.density_slices.append(density[self.z_index, :, :].copy())
            # The binary fields have axis order z,y,x, whereas mesh positions are x,y,z.
            locations = (self.skins[frame].reshape(-1, 3) - origin) / spacing
            grid_coordinates = locations[:, ::-1].T
            self.specific_vorticity.append(map_coordinates(
                magnitude, grid_coordinates, order=1, mode="grid-wrap",
            ))
            if with_vorticity:
                field = self.load_field(folder / f"vort_{index:04d}.f32", grid)
                if np.min(field) < 0:
                    raise ValueError("Vorticity magnitudes must be nonnegative.")
                vorticity.append(map_coordinates(field, grid_coordinates, order=1, mode="grid-wrap"))
        self.density_slices = np.stack(self.density_slices)
        self.specific_vorticity = np.stack(self.specific_vorticity)
        self.vorticity = np.stack(vorticity) if with_vorticity else None

    @staticmethod
    def load_field(path, grid):
        field = np.fromfile(path, dtype="<f4").reshape((grid,) * 3)
        if not np.all(np.isfinite(field)):
            raise ValueError(f"Nonfinite values in {path}")
        return field

    def interpolation_at(self, time):
        upper = int(np.clip(np.searchsorted(self.times, time, side="right"), 1, len(self.times) - 1))
        lower = upper - 1
        weight = (time - self.times[lower]) / (self.times[upper] - self.times[lower])
        return lower, upper, weight

    def fields_at(self, time):
        lower, upper, weight = self.interpolation_at(time)
        density = (1 - weight) * self.density_slices[lower] + weight * self.density_slices[upper]
        magnitude = (1 - weight) * self.specific_vorticity[lower] + weight * self.specific_vorticity[upper]
        return density, magnitude


def density_colors(normalized):
    return np.stack([
        np.interp(normalized, [-1.0, 0.0, 1.0], DENSITY_PALETTE[:, channel])
        for channel in range(3)
    ], axis=-1).astype(np.uint8)


def density_inset(density, size, density_span):
    normalized = (density[::-1] - 1.0) / density_span
    tile = density_colors(normalized)
    return Image.fromarray(tile).resize((size, size), Image.Resampling.BICUBIC)


def annotate(image, time, density, density_span, slice_coordinate, scale_seconds):
    width, height = image.size
    scale = width / 1440
    font = clock_font(max(11, round(17 * scale)))
    main = clock_font(max(13, round(23 * scale)))
    low_color = (156, 180, 194)
    white = (233, 246, 250)
    rule = (43, 59, 74)
    draw_simulation_clock(image, time * scale_seconds)
    draw = ImageDraw.Draw(image)

    title_x = round(width * 0.22)
    title_y = round(height * 0.071)
    draw.text((title_x, title_y), "Barotropic Euler", fill=white, anchor="lt", font=main)
    draw.text(
        (title_x, title_y + round(31 * scale)), "Tube intensity   |ω| / ρ",
        fill=low_color, anchor="lt", font=font,
    )

    x = round(width * 0.755)
    y = round(height * 0.32)
    size = round(min(width * 0.20, height * 0.48))
    draw.text((x, y - round(41 * scale)), "Density", fill=white, anchor="lt", font=main)
    slice_text = "Mid-plane slice" if abs(slice_coordinate) < 1e-9 else f"Slice   z = {slice_coordinate:.2g}"
    draw.text((x + size, y - round(36 * scale)), slice_text,
              fill=low_color, anchor="rt", font=font)
    image.paste(density_inset(density, size, density_span), (x, y))
    draw.rectangle((x - 1, y - 1, x + size, y + size), outline=rule, width=1)

    legend_y = y + size + round(18 * scale)
    ramp = np.linspace(-1, 1, size)
    ramp_rgb = density_colors(ramp[None, :])
    image.paste(Image.fromarray(ramp_rgb).resize((size, max(4, round(7 * scale)))), (x, legend_y))
    label_y = legend_y + round(14 * scale)
    draw.text((x, label_y), "Lower ρ", fill=low_color, anchor="lt", font=font)
    draw.text((x + size, label_y), "Higher ρ", fill=low_color, anchor="rt", font=font)
    return image


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--poster", type=Path)
    parser.add_argument("--poster-time", type=float, help="native solver time for poster, default midpoint")
    parser.add_argument("--end-time", type=float, help="native solver time for last frame, default last snapshot")
    parser.add_argument("--seconds-per-unit", type=float, default=450.0, help="simulation clock seconds per solver unit")
    parser.add_argument("--duration", type=float, default=30.0, help="playback seconds")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=810)
    args = parser.parse_args()
    if not (args.output or args.poster):
        parser.error("provide --output or --poster")
    if args.width < 640 or args.height < 360 or args.width % 2 or args.height % 2 or args.fps < 1:
        parser.error("provide positive FPS and even frame dimensions of at least 640 × 360")
    if not np.isfinite(args.seconds_per_unit) or args.seconds_per_unit <= 0:
        parser.error("seconds-per-unit must be finite and positive")
    if not np.isfinite(args.duration) or args.duration <= 0 or round(args.duration * args.fps) < 2:
        parser.error("the video needs at least two frames")
    return args


def main():
    args = options()
    tubes = BarotropicSnapshots(args.input)
    start = float(tubes.times[0])
    end = float(tubes.times[-1] if args.end_time is None else args.end_time)
    if not start < end <= tubes.times[-1] + 1e-10:
        raise ValueError("The film must fit inside the saved simulation interval.")
    poster_time = (start + end) / 2 if args.poster_time is None else args.poster_time
    if args.poster and not start <= poster_time <= end:
        raise ValueError("The poster must fit inside the film interval.")

    chosen = tubes.times <= end
    scene_width = round(args.width * 0.735)
    display_size = (scene_width, args.height)
    raster_size = tuple(round(1.13 * axis) for axis in display_size)
    full_background = backdrop(args.width, args.height)
    close_background = full_background.crop((0, 0, *display_size)).resize(raster_size, Image.Resampling.BICUBIC)
    camera, floor = frame_camera(*raster_size, [*tubes.skins[chosen], tubes.sample(end)])
    plain_scene = np.asarray(close_background)
    floor_grid = np.asarray(draw_grid(close_background, camera, camera.target, floor))
    distance_from_edge = np.linspace(1.0, 0.0, raster_size[0])
    grid_opacity = np.minimum(distance_from_edge / 0.08, 1.0)[None, :, None]
    scene_background = np.round(plain_scene * (1 - grid_opacity) + floor_grid * grid_opacity).astype(np.uint8)

    low, high = np.percentile(tubes.specific_vorticity[chosen], [8, 94])
    magnitude_span = max(float(high - low), 1e-9)
    max_rho_deviation = float(np.max(np.abs(tubes.density_slices[chosen] - 1.0)))
    density_span = max(0.01, np.ceil(100 * max_rho_deviation) / 100)

    def render(time):
        skin = tubes.sample(time)
        density, magnitude = tubes.fields_at(time)
        positions = camera.project(skin.reshape(-1, 3))
        scaled = np.clip((magnitude - low) / magnitude_span, 0.0, 1.0)
        palette = tubes.colors * (0.63 + 0.61 * scaled[:, None])
        colors = paint_surface(camera, normals_at(skin), palette, positions[:, 2])
        canvas = scene_background.copy()
        rasterize(canvas, positions, tubes.faces, tubes.shells, colors)
        image = full_background.copy()
        image.paste(Image.fromarray(canvas).resize(display_size, Image.Resampling.LANCZOS), (0, 0))
        return annotate(image, time, density, density_span, tubes.z_coordinate, args.seconds_per_unit)

    if args.poster:
        args.poster.parent.mkdir(parents=True, exist_ok=True)
        render(poster_time).save(args.poster)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        process = encoder(args)
        moments = np.linspace(start, end, round(args.duration * args.fps))
        try:
            for index, time in enumerate(moments, 1):
                process.stdin.write(render(time).tobytes())
                if index % (args.fps * 5) == 0 or index == len(moments):
                    print(f"Rendered {index}/{len(moments)} frames", flush=True)
        except BaseException:
            process.kill()
            process.wait()
            raise
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the barotropic film.")


if __name__ == "__main__":
    main()
