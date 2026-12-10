#!/usr/bin/env python3
"""Render one matched compressible Euler/Navier–Stokes comparison from the C++ fields."""

import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.font_manager import FontProperties
from matplotlib.mathtext import math_to_image
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import map_coordinates

from render_video import (
    Camera, Simulation, backdrop, clock_font, component_colors, draw_grid, encoder,
    paint_surface, rasterize, unit,
)
from render_vorticity_comparison import INK, RULE, SECONDARY, SURFACE_PALETTE, draw_surface_scale


ACCENT = (249, 211, 101)


def math_image(expression, size, color):
    with BytesIO() as output, rc_context({"savefig.transparent": True}):
        math_to_image(f"${expression}$", output, prop=FontProperties(size=size),
                      dpi=144, format="png", color=np.asarray(color) / 255)
        output.seek(0)
        image = Image.open(output).convert("RGBA")
        image = image.crop(image.getbbox())
        return image.resize(tuple(round(side / 2) for side in image.size), Image.Resampling.LANCZOS)


def paste_centered(canvas, overlay, x, y):
    canvas.paste(overlay, (round(x - overlay.width / 2), round(y - overlay.height / 2)), overlay)


class Slide:
    def __init__(self, args, viscosity):
        self.middle = args.width // 2
        self.scale = min(args.width / 1440, args.height / 810)
        self.contour_description = ("Contour at the same fraction of each peak" if args.relative_contour
                                    else "Intensity inside a shared contour")
        self.top = round(196 * self.scale)
        self.bottom = args.height - round(102 * self.scale)
        self.background = backdrop(args.width, args.height)
        draw = ImageDraw.Draw(self.background)
        label = (
            r"\frac{D\boldsymbol{\omega}}{Dt} = "
            r"(\boldsymbol{\omega}\!\cdot\!\nabla)\mathbf{u}"
            r" - \boldsymbol{\omega}(\nabla\!\cdot\!\mathbf{u})"
            r" + \frac{\nabla\rho\times\nabla p}{\rho^2}"
        )
        formula = math_image(label, self.font_size(32), INK)
        viscous = math_image(r"+\,\mathcal{V}", self.font_size(32), ACCENT)
        separation = round(12 * self.scale)
        start = (args.width - formula.width - viscous.width - separation) // 2
        paste_centered(self.background, formula, start + formula.width / 2, 44 * self.scale)
        paste_centered(self.background, viscous, start + formula.width + separation + viscous.width / 2,
                       45 * self.scale)
        definitions = math_image(
            r"\boldsymbol{\omega}=\nabla\times\mathbf{u}"
            r"\qquad \mathcal{V}=\nabla\times\left(\rho^{-1}\nabla\!\cdot\!\boldsymbol{\tau}\right)"
            r"\qquad p=p(\rho)\;\Rightarrow\;\nabla\rho\times\nabla p=0",
            self.font_size(19), SECONDARY,
        )
        paste_centered(self.background, definitions, self.middle, 93 * self.scale)
        inset = round(56 * self.scale)
        draw.line((inset, 120 * self.scale, args.width - inset, 120 * self.scale), fill=RULE)

        panel_terms = (
            ("Inviscid · Euler", r"\mu=0\qquad\mathcal{V}=0", SECONDARY),
            ("Viscous · Navier–Stokes", rf"\mu={viscosity:g}\qquad\mathcal{{V}}\not\equiv0", ACCENT),
        )
        for x, (name, term, color) in zip((self.middle / 2, self.middle * 1.5), panel_terms):
            draw.text((x, 151 * self.scale), name, font=clock_font(self.font_size(27)), fill=INK, anchor="mm")
            paste_centered(self.background, math_image(term, self.font_size(20), color), x, 181 * self.scale)

        draw.text((self.middle, args.height - 73 * self.scale), "Vorticity magnitude  |ω|", fill=INK,
                  font=clock_font(self.font_size(17)), anchor="mm")
        draw_surface_scale(draw, self.middle, args.height - round(59 * self.scale), self.scale)
        self.rules = (inset, args.width - inset)

    def font_size(self, points):
        return max(10, round(self.scale * points))

    def frame(self, panels, time, verified_time, verified_caption, evidence=None, line_opacity=0.0):
        image = self.background.copy()
        for panel, picture in enumerate(panels):
            image.paste(picture, (self.middle * panel, self.top))
        draw = ImageDraw.Draw(image, "RGBA")
        draw.line((self.middle, 135 * self.scale, self.middle, self.bottom - 8 * self.scale), fill=RULE)
        draw.line((self.rules[0], self.bottom + 9 * self.scale,
                   self.rules[1], self.bottom + 9 * self.scale), fill=RULE)
        draw.text((self.rules[0], image.height - 55 * self.scale), "SIMULATION TIME", fill=SECONDARY,
                  font=clock_font(self.font_size(13)), anchor="lm")
        draw.text((self.rules[0], image.height - 29 * self.scale), f"t = {time:.3f}", fill=INK,
                  font=clock_font(self.font_size(20), monospaced=True), anchor="lm")
        descriptions = (
            (self.contour_description, max(0.0, 1.0 - 2.0 * line_opacity)),
            ("Instantaneous vortex lines", max(0.0, 2.0 * line_opacity - 1.0)),
        )
        for display, opacity in descriptions:
            if opacity:
                draw.text((self.middle, image.height - 31 * self.scale), display,
                          fill=(*SECONDARY, round(255 * opacity)), font=clock_font(self.font_size(13)), anchor="mm")
        if evidence is not None:
            for x, panel in zip((self.middle / 2, self.middle * 1.5), evidence):
                draw.text((x, self.bottom - 18 * self.scale), panel[1], fill=(*INK, round(255 * line_opacity)),
                          font=clock_font(self.font_size(17)), anchor="mm")
        elif verified_time is not None and time >= verified_time:
            draw.text((self.rules[1], image.height - 47 * self.scale), verified_caption,
                      fill=ACCENT, font=clock_font(self.font_size(17)), anchor="rm")
        return image


def matched_runs(left, right):
    metadata = [json.loads((sim.folder / "metadata.json").read_text()) for sim in (left, right)]
    keys = ("case", "grid", "origin", "box_length", "core_sigma", "circulation", "ring_radius", "gamma",
            "sound_speed_ref", "density_amplitude", "ring_tilt_degrees")
    shared = min(len(left.times), len(right.times))
    times = left.times[:shared]
    if (
        any(metadata[0].get(key) != metadata[1].get(key) for key in keys)
        or metadata[0].get("ring_center_offset", 0.7) != metadata[1].get("ring_center_offset", 0.7)
        or not np.allclose(times, right.times[:shared], rtol=0, atol=1e-12)
        or not np.array_equal(left.volume(0), right.volume(0))
        or metadata[0].get("model") != "barotropic_compressible_euler"
        or metadata[1].get("model") != "barotropic_compressible_navier_stokes"
        or float(metadata[1].get("shear_viscosity", 0.0)) <= 0
    ):
        raise ValueError("Require matched barotropic Euler and viscous runs with the same initial field and time grid.")
    for prefix in ("density", "omega"):
        initial = [sim.folder / f"{prefix}_{sim.indices[0]:04d}.f32" for sim in (left, right)]
        if all(path.is_file() for path in initial) and initial[0].read_bytes() != initial[1].read_bytes():
            raise ValueError(f"Initial {prefix} fields differ in the matched comparison.")
    return float(metadata[1]["shear_viscosity"]), times


def fit_view(simulations, size, level, angle, elevation, start, end, trace_paths, relative_fraction):
    samples = list(trace_paths)
    for sim in simulations:
        frames = np.flatnonzero((sim.times >= start) & (sim.times <= end))
        for index in frames:
            field = sim.volume(index)
            contour = level if relative_fraction is None else relative_fraction * float(field.max())
            positions = np.argwhere(field > contour)[:, ::-1] * sim.spacing + sim.origin
            if sim.markers is not None:
                center = sim.markers[index].mean(axis=(0, 1))
                positions -= sim.period * np.round((positions - center) / sim.period)
            samples.append(positions)
        sim.cache.clear()
    positions = np.concatenate(samples)
    if len(positions) == 0:
        raise ValueError("No vorticity core appears at the requested contour level.")
    width, height = size
    camera = Camera(width, height, positions.mean(axis=0), 1.0)
    azimuth, tilt = np.deg2rad([angle, elevation])
    camera.towards = np.array([np.cos(azimuth) * np.cos(tilt), np.sin(azimuth) * np.cos(tilt), np.sin(tilt)])
    camera.right = unit(np.cross([0.0, 0.0, 1.0], camera.towards))
    camera.up = np.cross(camera.towards, camera.right)
    axes = np.stack((camera.right, camera.up))
    projected = np.einsum("ij,kj->ik", positions, axes)
    low, high = np.quantile(projected, [0.003, 0.997], axis=0)
    camera.target += np.einsum("i,ij->j", (low + high) / 2 - np.einsum("ij,j->i", axes, camera.target), axes)
    camera.scale = np.min(np.array([0.78 * width, 0.77 * height]) / (high - low))
    floor = float(np.quantile(positions[:, 2], 0.003)) - 0.18
    return camera, floor


def inside_strength(simulation, field, vertices, normals):
    # A single isosurface carries one scalar value everywhere. Sample the strongest
    # nearby interior value along its normal to show changing core strength.
    grid_points = (vertices - simulation.origin) / simulation.spacing
    cell_ratio = simulation.grid / simulation.source_grid
    return np.max([
        map_coordinates(field, (grid_points - distance * cell_ratio * normals)[:, ::-1].T,
                        order=1, mode="grid-wrap")
        for distance in np.linspace(0.5, 2.5, 9)
    ], axis=0)


def evidence_frames(path, times):
    if path is None:
        return {}
    data = json.loads(path.read_text())
    evidence = {}
    for stage, event in data.items():
        if stage not in ("opening", "closing") or len(event["panels"]) != 2:
            raise ValueError("Evidence needs an opening or closing snapshot with two panels.")
        time = float(event["time"])
        if not np.any(np.isclose(time, times, rtol=0, atol=1e-10)):
            raise ValueError("A traced line must be shown at its matching solver snapshot.")
        panels = []
        for panel in event["panels"]:
            lines = []
            with np.load(path.parent / panel["file"]) as source:
                for name in panel["curves"]:
                    trace = np.asarray(source[name], dtype=np.float64)
                    if trace.ndim != 2 or trace.shape[1] != 3 or len(trace) < 3 or not np.isfinite(trace).all():
                        raise ValueError(f"Invalid recorded vortex line {name}.")
                    closed = name.startswith("closed_")
                    if closed and np.linalg.norm(trace[0] - trace[-1]) > 1e-5:
                        raise ValueError(f"The recorded vortex line {name} did not close.")
                    lines.append((trace[:-1] if closed else trace, closed))
            panels.append((lines, panel.get("label", "")))
        evidence[stage] = (time, panels)
    return evidence


def line_surface(paths, radius):
    """Give the recorded field curves a uniform visual width with correct depth."""
    vertices, faces, normals, shells = [], [], [], []
    offset = 0
    azimuths = 12
    angle = np.linspace(0.0, 2.0 * np.pi, azimuths, endpoint=False)[None, :, None]
    for shell, (curve, closed) in enumerate(paths):
        tangent = np.roll(curve, -1, axis=0) - np.roll(curve, 1, axis=0)
        if not closed:
            tangent[0] = curve[1] - curve[0]
            tangent[-1] = curve[-1] - curve[-2]
        tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-12)
        basis = np.identity(3)[np.argmin(abs(tangent[0]))]
        normal = np.empty_like(tangent)
        for index, direction in enumerate(tangent):
            basis = unit(basis - np.dot(basis, direction) * direction)
            normal[index] = basis
        binormal = np.cross(tangent, normal)
        if closed:
            final_normal = unit(normal[-1] - np.dot(normal[-1], tangent[0]) * tangent[0])
            residual = np.arctan2(np.dot(final_normal, binormal[0]), np.dot(final_normal, normal[0]))
            twist = np.linspace(0.0, -residual, len(curve))[:, None]
            normal = np.cos(twist) * normal + np.sin(twist) * binormal
            binormal = np.cross(tangent, normal)
        radial = np.cos(angle) * normal[:, None, :] + np.sin(angle) * binormal[:, None, :]
        mesh = curve[:, None, :] + radius * radial
        grid = offset + np.arange(len(curve) * azimuths).reshape(len(curve), azimuths)
        along = np.roll(grid, -1, axis=0)
        around = np.roll(grid, -1, axis=1)
        diagonal = np.roll(along, -1, axis=1)
        upper = np.stack((grid, along, diagonal), axis=-1)
        lower = np.stack((grid, diagonal, around), axis=-1)
        triangles = np.concatenate((upper, lower), axis=1)
        if not closed:
            triangles = triangles[:-1]
        vertices.append(mesh.reshape(-1, 3))
        normals.append(radial.reshape(-1, 3))
        faces.append(triangles.reshape(-1, 3))
        shells.append(np.full(faces[-1].shape[0], shell, dtype=np.int32))
        offset += len(curve) * azimuths
    return tuple(np.concatenate(parts) for parts in (vertices, faces, normals, shells))


def palette_colors(strength, lighting, peak):
    factor = np.clip(strength / peak, 0.0, 1.0)
    anchors = np.linspace(0.0, 1.0, len(SURFACE_PALETTE))
    rgb = np.column_stack([np.interp(factor, anchors, channel) for channel in SURFACE_PALETTE.T])
    return rgb * lighting


def ease_motion(fractions):
    # Ramp into and out of constant playback speed over short intervals.
    ramp = 0.09
    leading = np.minimum(fractions, ramp)
    trailing = np.maximum(fractions - (1.0 - ramp), 0.0)
    return (fractions - leading + (leading**2 - trailing**2) / (2 * ramp)) / (1.0 - ramp)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inviscid", type=Path, required=True)
    parser.add_argument("--viscous", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--poster", type=Path)
    parser.add_argument("--poster-time", type=float)
    parser.add_argument("--end-time", type=float)
    parser.add_argument("--midpoint-time", type=float)
    parser.add_argument("--iso-fraction", type=float, default=0.13,
                        help="shared contour level as a fraction of the initial peak")
    parser.add_argument("--relative-contour", action="store_true",
                        help="show the same relative contour in each instantaneous field, with a shared color scale")
    parser.add_argument("--azimuth", type=float, default=-44.0)
    parser.add_argument("--elevation", type=float, default=31.0)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--verified-time", type=float,
                        help="first displayed time for an independently verified right-panel finding")
    parser.add_argument("--verified-caption", default="Reconnected vortex tubes")
    parser.add_argument("--line-evidence", type=Path,
                        help="optional manifest of matched snapshots with numerically verified vortex-line paths")
    args = parser.parse_args()
    if not args.output and not args.poster:
        parser.error("set --output, --poster, or both")
    if not 0 < args.iso_fraction < 1 or not -89 < args.elevation < 89 or args.fps < 1:
        parser.error("invalid contour level, camera, or frame rate")
    if min(args.width, args.height) <= 300 or args.width % 2 or args.height % 2:
        parser.error("use even output dimensions greater than 300 pixels")
    return args


def main():
    args = options()
    left, right = simulations = [Simulation(folder, spatial_refinement=2) for folder in (args.inviscid, args.viscous)]
    viscosity, shared_times = matched_runs(left, right)
    evidence = evidence_frames(args.line_evidence, shared_times)
    start = float(evidence["opening"][0] if "opening" in evidence else shared_times[0])
    end = float(evidence["closing"][0] if "closing" in evidence else shared_times[-1])
    if args.end_time is not None:
        end = args.end_time
    if "closing" in evidence and end != evidence["closing"][0]:
        raise ValueError("End the video at the exact closing evidence snapshot.")
    if not start < end <= shared_times[-1]:
        raise ValueError("The playback interval must be within the matched simulations.")
    slide = Slide(args, viscosity)
    size = (slide.middle, slide.bottom - slide.top)
    raster_size = tuple(round(1.5 * side) for side in size)
    peak = float(left.volume(0).max())
    level = peak * args.iso_fraction
    scale_high = 1.05 * peak
    fraction = args.iso_fraction if args.relative_contour else None
    trace_paths = [trace for _, panels in evidence.values() for lines, _ in panels for trace, _ in lines]
    camera, floor = fit_view(simulations, raster_size, level, args.azimuth, args.elevation,
                             start, end, trace_paths, fraction)
    background = np.asarray(draw_grid(backdrop(*raster_size), camera, camera.target, floor))

    def render_panels(time, line_panels=None):
        panels = []
        for index, sim in enumerate(simulations):
            field, _, center = sim.sample(time)
            if line_panels is None:
                contour = level if fraction is None else fraction * float(field.max())
                surface = sim.surface(field, center, contour)
            else:
                surface = line_surface(line_panels[index][0], 0.052)
            canvas = background.copy()
            if surface is not None:
                if line_panels is None:
                    vertices, faces, normals = surface
                    faces, shells, _ = component_colors(vertices, faces, None, sim.period / sim.source_grid)
                    strength = inside_strength(sim, field, vertices, normals)
                else:
                    vertices, faces, normals, shells = surface
                    centerlines = np.concatenate([points for points, _ in line_panels[index][0]])
                    grid = ((centerlines - sim.origin) / sim.spacing)[:, ::-1].T
                    core_strength = map_coordinates(field, grid, order=3, mode="grid-wrap")
                    strength = np.repeat(core_strength, len(vertices) // len(centerlines))
                depth = camera.project(vertices)
                white = np.full((len(depth), 3), 220.0)
                luminance = paint_surface(camera, normals, white, depth[:, 2])
                lighting = 0.58 + 0.42 * luminance[:, :1] / 255.0
                rasterize(canvas, depth, faces, shells, palette_colors(strength, lighting, scale_high))
            panels.append(Image.fromarray(canvas).resize(size, Image.Resampling.LANCZOS))
        return panels

    def write_bookend(video, stage, fade_frames):
        time, line_panels = evidence[stage]
        lines = render_panels(time, line_panels)
        contours = render_panels(time)
        held_frame = slide.frame(lines, time, args.verified_time, args.verified_caption, line_panels, 1.0).tobytes()
        fade = np.linspace(0.0, 1.0, fade_frames + 1)[1:]
        fade = fade**2 * (3.0 - 2.0 * fade)
        if stage == "opening":
            for _ in range(2 * args.fps - fade_frames):
                video.stdin.write(held_frame)
            fade = 1.0 - fade
        for opacity in fade:
            panels = [Image.blend(contour, line, opacity) for contour, line in zip(contours, lines)]
            video.stdin.write(slide.frame(panels, time, args.verified_time, args.verified_caption,
                                          line_panels, opacity).tobytes())
        if stage == "closing":
            for _ in range(4 * args.fps):
                video.stdin.write(held_frame)

    if args.poster:
        poster_time = start if args.poster_time is None else args.poster_time
        if not start <= poster_time <= end:
            raise ValueError("Poster time must be in the displayed interval.")
        args.poster.parent.mkdir(parents=True, exist_ok=True)
        matching = next((panels for time, panels in evidence.values() if abs(time - poster_time) < 1e-10), None)
        slide.frame(render_panels(poster_time, matching), poster_time, args.verified_time,
                    args.verified_caption, matching, float(matching is not None)).save(args.poster)
    if args.output:
        fade_frames = round(1.5 * args.fps)
        intro = 2 * args.fps if "opening" in evidence else 0
        outro = 4 * args.fps + fade_frames if "closing" in evidence else 0
        fractions = np.linspace(0.0, 1.0, 30 * args.fps - intro - outro)
        if evidence:
            fractions = ease_motion(fractions)
        times = start + fractions * (end - start)
        if args.midpoint_time is not None:
            if not start < args.midpoint_time < end:
                raise ValueError("Midpoint time must be in the displayed interval.")
            times = PchipInterpolator([0.0, 0.5, 1.0], [start, args.midpoint_time, end])(fractions)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        video = encoder(args, crf=15)
        try:
            if intro:
                write_bookend(video, "opening", fade_frames)
            for index, time in enumerate(times, start=1):
                panels = render_panels(time)
                video.stdin.write(slide.frame(panels, time, args.verified_time, args.verified_caption).tobytes())
                if index % 150 == 0 or index == len(times):
                    print(f"Rendered {index}/{len(times)} frames", flush=True)
            if outro:
                write_bookend(video, "closing", fade_frames)
            video.stdin.close()
            if video.wait() != 0:
                raise RuntimeError("FFmpeg could not encode the comparison.")
        except BaseException:
            video.kill()
            video.wait()
            raise


if __name__ == "__main__":
    main()
