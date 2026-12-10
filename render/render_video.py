#!/usr/bin/env python3
"""Render constant-vorticity-magnitude surfaces from the C++ Euler simulation."""

import argparse
import csv
import json
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.signal import resample
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes


COLORS = np.array([[57, 226, 213], [255, 143, 130]], dtype=np.float64)


class Simulation:
    """Read the solver's periodic sampling grid and material tracer output."""

    def __init__(self, folder, smooth_sigma=0.0, spatial_refinement=1):
        self.folder = folder
        self.smooth_sigma = smooth_sigma
        metadata = json.loads((folder / "metadata.json").read_text())
        self.source_grid = int(metadata["grid"])
        self.grid = self.source_grid * spatial_refinement
        self.origin = np.asarray(metadata["origin"], dtype=float)
        self.spacing = float(metadata["spacing"]) / spatial_refinement
        self.period = self.grid * self.spacing
        self.marker_points = int(metadata.get("marker_points", 0))
        self.ring_count = int(metadata.get("ring_count", 0))
        self.case = metadata.get("case", "hopf")
        with (folder / "diagnostics.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        self.indices = [int(row["index"]) for row in rows]
        self.times = np.array([float(row["time"]) for row in rows])
        if len(self.times) < 2 or not np.all(np.diff(self.times) > 0):
            raise ValueError("The simulation must have ordered snapshot times.")
        self.cache = {}
        self.markers = self._load_tracers("centers", self.marker_points)

    def _load_tracers(self, prefix, points):
        if points == 0 or self.ring_count == 0:
            return None
        markers = []
        for index in self.indices:
            path = self.folder / f"{prefix}_{index:04d}.f32"
            if not path.is_file():
                return None
            value = np.fromfile(path, dtype="<f4").astype(float)
            markers.append(value.reshape(self.ring_count, points, 3))
        markers = np.stack(markers)
        # Keep each material tracer continuous across the periodic box seam.
        shift = np.diff(markers, axis=0)
        shift -= self.period * np.round(shift / self.period)
        return np.concatenate([markers[:1], markers[:1] + np.cumsum(shift, axis=0)])

    def volume(self, index):
        if index not in self.cache:
            path = self.folder / f"vort_{self.indices[index]:04d}.f32"
            field = np.fromfile(path, dtype="<f4").reshape((self.source_grid,) * 3)
            if self.smooth_sigma > 0.0:
                field = gaussian_filter(field, sigma=self.smooth_sigma, mode="wrap")
            if self.grid != self.source_grid:
                # Interpolate the periodic display grid while preserving its origin.
                for axis in range(3):
                    field = resample(field, self.grid, axis=axis)
                np.maximum(field, 0, out=field)
            self.cache[index] = field
        return self.cache[index]

    def sample(self, target_time):
        next_frame = min(int(np.searchsorted(self.times, target_time, side="right")), len(self.times) - 1)
        first_frame = max(0, next_frame - 1)
        interval = self.times[next_frame] - self.times[first_frame]
        weight = (target_time - self.times[first_frame]) / interval if interval else 0.0
        field = self.volume(first_frame)
        if weight:
            field = (1.0 - weight) * field + weight * self.volume(next_frame)
        self.cache = {i: v for i, v in self.cache.items() if i in (first_frame, next_frame, 0)}
        if self.markers is None:
            return field, None, self.origin + 0.5 * self.period
        markers = (1.0 - weight) * self.markers[first_frame] + weight * self.markers[next_frame]
        return field, markers, markers.mean(axis=(0, 1))

    def surface(self, field, center, level):
        midpoint = (center - self.origin) / self.spacing
        first = np.floor(midpoint).astype(int) - self.grid // 2
        corners = ((first[2] + np.arange(self.grid + 1)) % self.grid,
                   (first[1] + np.arange(self.grid + 1)) % self.grid,
                   (first[0] + np.arange(self.grid + 1)) % self.grid)
        domain = field[np.ix_(*corners)]
        if not (float(domain.min()) < level < float(domain.max())):
            return None
        vertices, faces, normals, _ = marching_cubes(domain, level=level, allow_degenerate=False)
        smooth_normals = -np.column_stack([
            map_coordinates(slope, vertices.T, order=1, mode="nearest")
            for slope in np.gradient(domain)
        ])
        length = np.linalg.norm(smooth_normals, axis=1)
        smooth = length > 1.0e-10
        normals[smooth] = smooth_normals[smooth] / length[smooth, None]
        vertices = (vertices[:, ::-1] + first) * self.spacing + self.origin
        return vertices, faces, normals[:, ::-1].copy()


def unit(vector):
    return vector / np.linalg.norm(vector)


def dot_rows(vectors, direction):
    return np.einsum("ij,j->i", vectors, direction)


class Camera:
    """Fixed-angle orthographic projection for comparing tube widths."""

    def __init__(self, width, height, target, span):
        self.width = width
        self.height = height
        self.target = target
        azimuth = np.deg2rad(-44.0)
        elevation = np.deg2rad(31.0)
        self.towards = np.array([np.cos(azimuth) * np.cos(elevation),
                                 np.sin(azimuth) * np.cos(elevation), np.sin(elevation)])
        self.right = unit(np.cross(np.array([0.0, 0.0, 1.0]), self.towards))
        self.up = np.cross(self.towards, self.right)
        self.scale = min(width * 0.44, height * 0.425) / span

    def project(self, points):
        delta = points - self.target
        return np.column_stack([0.50 * self.width + self.scale * dot_rows(delta, self.right),
                                0.48 * self.height - self.scale * dot_rows(delta, self.up),
                                dot_rows(delta, self.towards)])


@njit(cache=True)
def rasterize(canvas, coordinates, triangles, triangle_shells, colors, field=None,
              palette=None, low=0.0, high=1.0):
    """Resolve the actual front surface at each pixel and shade tube crossings."""
    height, width, _ = canvas.shape
    x0 = max(0, int(np.floor(coordinates[:, 0].min())))
    x1 = min(width - 1, int(np.ceil(coordinates[:, 0].max())))
    y0 = max(0, int(np.floor(coordinates[:, 1].min())))
    y1 = min(height - 1, int(np.ceil(coordinates[:, 1].max())))
    if x1 < x0 or y1 < y0:
        return
    shape = (y1 - y0 + 1, x1 - x0 + 1)
    nearest = np.full(shape, -np.inf, dtype=np.float32)
    shell_id = np.full(shape, -1, dtype=np.int32)
    for triangle_index, triangle in enumerate(triangles):
        i, j, k = triangle
        ax, ay, az = coordinates[i]
        bx, by, bz = coordinates[j]
        cx, cy, cz = coordinates[k]
        determinant = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(determinant) < 1e-9:
            continue
        left = max(x0, int(np.floor(min(ax, bx, cx))))
        right = min(x1, int(np.ceil(max(ax, bx, cx))))
        top = max(y0, int(np.floor(min(ay, by, cy))))
        bottom = min(y1, int(np.ceil(max(ay, by, cy))))
        for y in range(top, bottom + 1):
            fy = y + 0.5 - cy
            row = y - y0
            for x in range(left, right + 1):
                fx = x + 0.5 - cx
                a = ((by - cy) * fx + (cx - bx) * fy) / determinant
                b = ((cy - ay) * fx + (ax - cx) * fy) / determinant
                c = 1.0 - a - b
                if a < 0.0 or b < 0.0 or c < 0.0:
                    continue
                z = a * az + b * bz + c * cz
                col = x - x0
                if z <= nearest[row, col]:
                    continue
                nearest[row, col] = z
                shell_id[row, col] = triangle_shells[triangle_index]
                if field is None:
                    for channel in range(3):
                        value = a * colors[i, channel] + b * colors[j, channel] + c * colors[k, channel]
                        canvas[y, x, channel] = np.uint8(value + 0.5)
                else:
                    # Interpolate the physical scalar before applying its display scale.
                    strength = a * field[i] + b * field[j] + c * field[k]
                    position = max(0.0, min((strength - low) * len(palette) / (high - low), len(palette)))
                    cut = round(position)
                    band = min(int(position), len(palette) - 1)
                    tone = a * colors[i, 0] + b * colors[j, 0] + c * colors[k, 0]
                    if 0 < cut < len(palette):
                        tone *= 1.0 - 0.24 * max(0.0, 1.0 - abs(position - cut) / 0.10)
                    for channel in range(3):
                        canvas[y, x, channel] = np.uint8(palette[band, channel] * tone + 0.5)
    # A soft contact shadow appears only on the farther tube at an overlap.
    radius = max(2, int(width / 144.0))
    h, w = shape
    for row in range(radius, h - radius):
        for col in range(radius, w - radius):
            current = shell_id[row, col]
            if current < 0:
                continue
            depth = nearest[row, col]
            shadow = 0.0
            for ray in range(8):
                dy = (-1, -1, 0, 1, 1, 1, 0, -1)[ray]
                dx = (0, 1, 1, 1, 0, -1, -1, -1)[ray]
                # The far sample rejects overlap work in open regions.
                far_y, far_x = row + dy * radius, col + dx * radius
                if shell_id[far_y, far_x] == current or nearest[far_y, far_x] <= depth + 0.035:
                    continue
                for offset in range(1, radius + 1):
                    y, x = row + dy * offset, col + dx * offset
                    if shell_id[y, x] >= 0 and shell_id[y, x] != current and nearest[y, x] > depth + 0.035:
                        weight = 1.0 - offset / (radius + 1.0)
                        shadow = max(shadow, weight * weight)
                        break
            if shadow > 0.0:
                for channel in range(3):
                    canvas[y0 + row, x0 + col, channel] = np.uint8(
                        canvas[y0 + row, x0 + col, channel] * (1.0 - 0.36 * shadow) + 0.5
                    )


def component_colors(vertices, faces, markers, spacing):
    """Discard only sub-voxel islands and bind each of the two shells to one hue."""
    edges = coo_matrix(
        (np.ones(faces.size, dtype=np.uint8),
         (faces.ravel(), np.roll(faces, -1, axis=1).ravel())),
        shape=(len(vertices), len(vertices)),
    )
    count, label = connected_components(edges, directed=False)
    lower = np.full((count, 3), np.inf)
    upper = np.full((count, 3), -np.inf)
    np.minimum.at(lower, label, vertices)
    np.maximum.at(upper, label, vertices)
    keep = np.any(upper - lower >= spacing, axis=1)
    faces = faces[keep[label[faces[:, 0]]]]
    base = np.broadcast_to(COLORS[0], (len(vertices), 3)).copy()
    if markers is None or len(markers) != 2:
        return faces, label[faces[:, 0]], base
    distances = np.column_stack([
        cKDTree(ring).query(vertices)[0] for ring in markers
    ])
    components = np.flatnonzero(keep)
    if len(components) == 2:
        first, second = (label == component for component in components)
        costs = np.vstack([distances[first].mean(axis=0), distances[second].mean(axis=0)])
        first_is_a = costs[0, 0] + costs[1, 1] <= costs[0, 1] + costs[1, 0]
        base[second if first_is_a else first] = COLORS[1]
    else:
        # Arbitrary simulation windows may contain a joined or fragmented surface.
        mix = 0.5 + 0.5 * np.tanh((distances[:, 0] - distances[:, 1]) / 0.095)
        base = base * (1 - mix[:, None]) + COLORS[1] * mix[:, None]
    return faces, label[faces[:, 0]], base


def paint_surface(camera, normals, base, depth):
    key = unit(0.64 * camera.towards + 0.66 * camera.up - 0.44 * camera.right)
    fill = unit(0.46 * camera.towards - 0.25 * camera.up + 0.57 * camera.right)
    facing = np.clip(dot_rows(normals, camera.towards), 0.0, 1.0)
    key_light = np.maximum(0.0, dot_rows(normals, key))
    fill_light = np.maximum(0.0, dot_rows(normals, fill))
    reflection = unit(key + camera.towards)
    gloss = np.maximum(0.0, dot_rows(normals, reflection)) ** 24
    rim = (1.0 - facing) ** 2
    light = 0.40 + 0.55 * key_light + 0.16 * fill_light
    rgb = base * light[:, None]
    rgb += gloss[:, None] * np.array([45.0, 50.0, 55.0])
    rgb += rim[:, None] * np.array([8.0, 18.0, 22.0])
    depth_tone = 0.84 + 0.16 * np.clip(0.5 + depth / 3.2, 0.0, 1.0)
    return np.clip(rgb * depth_tone[:, None], 0.0, 255.0)


def backdrop(width, height):
    y, x = np.ogrid[0:height, 0:width]
    center = np.exp(-((x / width - 0.55) / 0.37) ** 2 - ((y / height - 0.51) / 0.51) ** 2)
    ambient = 0.3 * np.exp(-((x / width - 0.78) / 0.24) ** 2 - ((y / height - 0.72) / 0.22) ** 2)
    color = np.array([6, 12, 21]) + center[..., None] * np.array([12, 21, 31])
    color += ambient[..., None] * np.array([16, 12, 21])
    return Image.fromarray(np.rint(color).astype(np.uint8))


def draw_grid(image, camera, anchor, floor):
    overlay = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(overlay)
    offsets = np.linspace(-2.3, 2.3, 11)
    fade = np.linspace(0.0, 1.0, 15)
    period = offsets[-1] - offsets[0]
    for axis in (0, 1):
        for index, value in enumerate(offsets):
            points = np.zeros((len(fade), 3))
            points[:, axis] = value
            points[:, 1 - axis] = offsets[0] + period * fade
            points[:, :2] += anchor[:2]
            points[:, 2] = floor
            screen = camera.project(points)
            for segment in range(len(fade) - 1):
                opacity = int(((0.30 + 0.70 * np.sin(np.pi * (segment + 0.5) / (len(fade) - 1)))
                               * np.sin(np.pi * (index + 1) / (len(offsets) + 1))) * 48)
                draw.line([tuple(screen[segment, :2]), tuple(screen[segment + 1, :2])],
                          fill=(65, 109, 131, opacity), width=1)
    return Image.alpha_composite(image.convert("RGBA"), overlay).convert("RGB")



@lru_cache(maxsize=16)
def clock_font(size, monospaced=False):
    if monospaced:
        paths = (
            "/System/Library/Fonts/Supplemental/Courier New.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        )
    else:
        paths = (
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        )
    for name in paths:
        if Path(name).is_file():
            return ImageFont.truetype(name, size)
    return ImageFont.load_default(size=size)


def draw_simulation_clock(image, seconds):
    """Draw simulation seconds, independent of elapsed playback time."""
    ticks = int(round(10 * seconds))
    whole_seconds, fraction = divmod(ticks, 10)
    minutes, second = divmod(whole_seconds, 60)
    scale = image.width / 1440
    x, y = round(65 * scale), round(53 * scale)
    draw = ImageDraw.Draw(image)
    draw.text((x, y), "SIMULATION TIME", fill=(153, 184, 202), anchor="lt",
              font=clock_font(max(9, round(15 * scale))))
    draw.text((x - round(scale), y + round(25 * scale)), f"{minutes:02d}:{second:02d}.{fraction}",
              fill=(233, 246, 250), anchor="lt", font=clock_font(max(15, round(37 * scale)), True))
    return image


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--poster", type=Path)
    parser.add_argument("--poster-at", type=float, default=0.15)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=810)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--start-time", type=float, help="first simulation time shown (defaults to first saved snapshot)")
    parser.add_argument("--end-time", type=float, help="last simulation time shown (defaults to last saved snapshot)")
    parser.add_argument("--turn-time", type=float, help="simulation time shown at the playback midpoint")
    parser.add_argument("--iso-fraction", type=float, default=0.50,
                        help="fixed isosurface level relative to initial display-field peak")
    parser.add_argument("--smooth-sigma", type=float, default=0.0,
                        help="periodic Gaussian display smoothing in grid cells")
    parser.add_argument("--clock-seconds-per-unit", type=float,
                        help="label the film using this number of seconds per solver time unit")
    parser.add_argument("--supersample", type=float, default=1.2)
    result = parser.parse_args()
    if not result.output and not result.poster:
        parser.error("supply --output, --poster, or both")
    if min(result.width, result.height, result.fps) <= 0 or (result.width % 2 or result.height % 2):
        parser.error("width, height, and fps must be positive, and dimensions must be even")
    if not 0 < result.iso_fraction < 1 or not 0 <= result.poster_at <= 1:
        parser.error("invalid iso-fraction or poster time")
    if not np.isfinite(result.smooth_sigma) or result.smooth_sigma < 0.0:
        parser.error("smooth-sigma must be a finite nonnegative value")
    if result.clock_seconds_per_unit is not None and (
            not np.isfinite(result.clock_seconds_per_unit) or result.clock_seconds_per_unit <= 0):
        parser.error("clock-seconds-per-unit must be finite and positive")
    if result.duration <= 0 or round(result.duration * result.fps) < 1 or result.supersample < 1:
        parser.error("duration must yield at least one frame and supersampling must be at least one")
    return result


def encoder(options, *, crf=17):
    binary = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    return subprocess.Popen(
        [binary, "-hide_banner", "-loglevel", "warning", "-y", "-f", "rawvideo",
         "-pixel_format", "rgb24", "-video_size", f"{options.width}x{options.height}",
         "-framerate", str(options.fps), "-i", "-", "-an", "-c:v", "libx264",
         "-preset", "fast", "-crf", str(crf), "-threads", "4", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", str(options.output)], stdin=subprocess.PIPE,
    )


def main():
    settings = options()
    sim = Simulation(settings.input, settings.smooth_sigma)
    start_time = sim.times[0] if settings.start_time is None else settings.start_time
    end_time = sim.times[-1] if settings.end_time is None else settings.end_time
    if not sim.times[0] - 1e-12 <= start_time < end_time <= sim.times[-1] + 1e-12:
        raise ValueError("The requested window must be inside the saved simulation interval.")
    time_warp = None
    if settings.turn_time is not None:
        if not start_time < settings.turn_time < end_time:
            raise ValueError("The midpoint time must be inside the requested window.")
        time_warp = PchipInterpolator([0.0, 0.5, 1.0], [start_time, settings.turn_time, end_time])
    level = settings.iso_fraction * float(np.max(sim.volume(0)))
    width = round(settings.width * settings.supersample)
    height = round(settings.height * settings.supersample)
    background = backdrop(width, height)
    _, _, grid_anchor = sim.sample(start_time)
    if sim.markers is None:
        span = sim.period / 4
        floor_height = 1.3
    else:
        first_index = max(0, int(np.searchsorted(sim.times, start_time, side="right")) - 1)
        last_index = int(np.searchsorted(sim.times, end_time, side="right"))
        visible_markers = sim.markers[first_index:last_index + 1]
        relative = visible_markers - visible_markers.mean(axis=(1, 2), keepdims=True)
        span = max(1.3, float(np.quantile(np.linalg.norm(relative, axis=-1), 0.99)) + 0.26)
        floor_height = max(1.2, grid_anchor[2] - float(np.min(visible_markers[..., 2])) + 0.45)

    def frame(fraction):
        time = (start_time + fraction * (end_time - start_time) if time_warp is None
                else float(time_warp(fraction)))
        field, material, target = sim.sample(time)
        viewpoint = 0.40 * target + 0.60 * grid_anchor
        camera = Camera(width, height, viewpoint, span)
        canvas = np.array(draw_grid(background, camera, grid_anchor, grid_anchor[2] - floor_height))
        surface = sim.surface(field, target, level)
        if surface is not None:
            vertices, faces, normals = surface
            faces, shells, base = component_colors(vertices, faces, material, sim.spacing)
            coordinates = camera.project(vertices)
            rgb = paint_surface(camera, normals, base, coordinates[:, 2])
            rasterize(canvas, coordinates, faces, shells, rgb)
        image = Image.fromarray(canvas)
        output_size = (settings.width, settings.height)
        if image.size != output_size:
            image = image.resize(output_size, Image.Resampling.LANCZOS)
        if settings.clock_seconds_per_unit is not None:
            draw_simulation_clock(image, time * settings.clock_seconds_per_unit)
        return image

    if settings.poster:
        settings.poster.parent.mkdir(parents=True, exist_ok=True)
        frame(settings.poster_at).save(settings.poster)
    if settings.output:
        settings.output.parent.mkdir(parents=True, exist_ok=True)
        frames = round(settings.duration * settings.fps)
        process = encoder(settings)
        try:
            for index in range(frames):
                process.stdin.write(frame(index / max(1, frames - 1)).tobytes())
                if (index + 1) % 150 == 0 or index + 1 == frames:
                    print(f"Rendered {index + 1}/{frames} frames", flush=True)
        except BaseException:
            process.kill()
            process.wait()
            raise
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the video")


if __name__ == "__main__":
    main()
