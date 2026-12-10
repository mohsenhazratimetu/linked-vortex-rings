#!/usr/bin/env python3
"""Compare |omega|/rho and |omega| on the same material tubes from a barotropic Euler run."""

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from render_barotropic import BarotropicSnapshots, density_inset
from render_jumps import frame_camera, normals_at
from render_video import backdrop, clock_font, draw_grid, encoder, paint_surface, rasterize


INK = (233, 246, 250)
SECONDARY = (153, 184, 202)
RULE = (43, 66, 83)
PARCEL_LINE = (111, 210, 207)
MATERIAL_LINE = (168, 190, 206)
GLYPH_OUTLINE = (13, 27, 42)
SURFACE_PALETTE = np.array([
    [52, 69, 146], [48, 90, 174], [43, 115, 191],
    [38, 142, 202], [45, 170, 192], [69, 194, 175],
    [109, 212, 153], [158, 224, 124], [206, 230, 98],
    [244, 225, 86], [254, 199, 75],
], dtype=np.float64)


def parcel_samples(folder, times, probe_id, include_line):
    with (folder / "cauchy_probes.csv").open(newline="") as stream:
        rows = [row for row in csv.DictReader(stream) if int(row["probe"]) == probe_id]
    sample_times = np.array([float(row["time"]) for row in rows])
    if sample_times.shape != times.shape or not np.allclose(sample_times, times, rtol=0, atol=1e-12):
        raise ValueError("The selected parcel must be present at every simulated time.")
    # The solver stores q(0)'s magnitude times the normalized separation of two
    # independently advected markers. Its initial-relative norm gives their stretch.
    fields = ("q", "omega", "cauchy") if include_line else ("q", "omega")
    vectors = np.array([[[float(row[f"{prefix}_{axis}"]) for axis in "xyz"]
                         for prefix in fields] for row in rows])
    magnitudes = np.linalg.norm(vectors, axis=-1)
    if not np.all(np.isfinite(magnitudes)) or np.any(magnitudes[0] <= 0):
        raise ValueError("The selected parcel must have finite, nonzero initial strengths.")
    positions = density_ratio = None
    if include_line:
        positions = np.array([[float(row[axis]) for axis in "xyz"] for row in rows])
        if not np.all(np.isfinite(positions)):
            raise ValueError("The material marker needs finite coordinates.")
        densities = np.array([float(row["density"]) for row in rows])
        if not np.all(np.isfinite(densities)) or np.any(densities <= 0):
            raise ValueError("The material marker needs a finite, positive density.")
        density_ratio = densities / densities[0]
    return magnitudes / magnitudes[0], positions, density_ratio, vectors / magnitudes[0, :, None]


def simulation_clock(seconds):
    ticks = int(round(10 * seconds))
    whole, fraction = divmod(ticks, 10)
    minute, second = divmod(whole, 60)
    return f"{minute:02d}:{second:02d}.{fraction}"


def draw_parcel_history(draw, normal_x, values, current_x, current_value, bounds, limits, scale):
    x0, y0, x1, y1 = bounds
    low, high = limits

    def ordinate(value):
        return y1 - (y1 - y0) * (value - low) / (high - low)

    baseline = ordinate(0.0)
    draw.line((x0, baseline, x1, baseline), fill=RULE, width=max(1, round(scale)))
    points = [(x0 + (x1 - x0) * t, ordinate(v)) for t, v in zip(normal_x, values)]
    tip = (x0 + (x1 - x0) * current_x, ordinate(current_value))
    if len(points) >= 1:
        draw.line([*points, tip], fill=PARCEL_LINE, width=max(1, round(2 * scale)), joint="curve")
    dot_size = max(2, round(3 * scale))
    draw.ellipse((tip[0] - dot_size, tip[1] - dot_size, tip[0] + dot_size, tip[1] + dot_size),
                 fill=PARCEL_LINE)
    percentage = f"{current_value:+.1f}%" if abs(current_value) >= 0.05 else "0.0%"
    draw.text((x1, y0 - round(15 * scale)), percentage.replace("-", "−"), fill=INK,
              anchor="rs", font=clock_font(max(12, round(24 * scale)), True))


def draw_surface_scale(draw, middle, y, scale):
    band_width = max(8, round(19 * scale))
    x = middle - len(SURFACE_PALETTE) * band_width // 2
    height = max(5, round(9 * scale))
    pad = max(5, round(8 * scale))
    font = clock_font(max(9, round(14 * scale)))
    draw.text((x - pad, y + height // 2), "Lower", fill=SECONDARY, anchor="rm", font=font)
    for band, color in enumerate(SURFACE_PALETTE):
        left = x + band * band_width
        draw.rectangle((left, y, left + band_width - 1, y + height), fill=tuple(color.astype(int)))
    draw.text((x + len(SURFACE_PALETTE) * band_width + pad, y + height // 2),
              "Higher", fill=SECONDARY, anchor="lm", font=font)


def draw_on_ring_vectors(draw, parcel, camera, vectors, magnitudes, panel_width, scale, scene_scale):
    """Draw true projected directions with a shared screen length at the initial time."""
    directions = np.column_stack((vectors @ camera.right, -(vectors @ camera.up))) * scene_scale
    projected_lengths = np.linalg.norm(directions, axis=1)
    if np.any(projected_lengths < 1e-10):
        return
    directions /= projected_lengths[:, None]
    material = directions[2]
    perpendicular = np.array([material[1], -material[0]])
    initial_length = 120 * scale
    datum = parcel - 0.38 * initial_length * material
    separation = 10 * scale * perpendicular
    line_start, vector_start = datum + separation, datum - separation
    line_end = line_start + initial_length * magnitudes[2] * material
    cap = 5 * scale * perpendicular
    thickness = max(2, round(3.5 * scale))
    outline_width = thickness + max(2, round(3 * scale))

    for panel, field in enumerate(directions[:2]):
        shift = np.array([panel * panel_width, 0.0])
        start = vector_start + shift
        tip = start + initial_length * magnitudes[panel] * field
        head_base = tip - 10 * scale * field
        wing = 5 * scale * np.array([field[1], -field[0]])
        connector = [tuple(line_start + shift), tuple(start)]
        draw.line(connector, fill=GLYPH_OUTLINE, width=outline_width)
        draw.line(connector, fill=MATERIAL_LINE, width=max(1, round(scale)))

        segments = [
            [tuple(line_start + shift), tuple(line_end + shift)],
            [tuple(line_start + shift - cap), tuple(line_start + shift + cap)],
            [tuple(line_end + shift - cap), tuple(line_end + shift + cap)],
        ]
        for segment in segments:
            draw.line(segment, fill=GLYPH_OUTLINE, width=outline_width)
        for segment in segments:
            draw.line(segment, fill=MATERIAL_LINE, width=thickness)

        shaft = [tuple(start), tuple(head_base)]
        triangle = [tuple(tip), tuple(head_base + wing), tuple(head_base - wing)]
        draw.line(shaft, fill=GLYPH_OUTLINE, width=outline_width)
        draw.polygon(triangle, fill=PARCEL_LINE, outline=GLYPH_OUTLINE, width=max(1, round(scale)))
        draw.line(shaft, fill=PARCEL_LINE, width=thickness)


def draw_vector_legend(draw, middle, y, scale):
    font = clock_font(max(9, round(14 * scale)))
    draw.text((middle - round(65 * scale), y), "Capped line  Material segment",
              fill=MATERIAL_LINE, anchor="rm", font=font)
    draw.text((middle + round(65 * scale), y), "Arrow  Field vector",
              fill=PARCEL_LINE, anchor="lm", font=font)


def draw_material_stretch(draw, width, height, measured, maximum, parcel, density_ratio):
    middle = width // 2
    scale = min(width / 1440, height / 810)
    label_font = clock_font(max(8, round(16 * scale)))
    number_font = clock_font(max(9, round(19 * scale)), True)
    tick_font = clock_font(max(8, round(12 * scale)), True)
    draw.text((middle, round(0.831 * height)), f"Local density {density_ratio:.1%} of start",
              fill=INK, anchor="mm", font=label_font)
    labels = ("Specific vorticity", "Vorticity")
    line_stretch = measured[2]
    for panel, label in enumerate(labels):
        offset = panel * middle
        label_x = offset + round(0.064 * middle)
        bar_left = offset + round(0.285 * middle)
        bar_right = offset + round(0.823 * middle)
        value_x = offset + round(0.944 * middle)
        bar_width = bar_right - bar_left
        initial_x = round(bar_left + bar_width / maximum)
        rows = (
            ("Material line", line_stretch, MATERIAL_LINE, round(0.879 * height)),
            (label, measured[panel], PARCEL_LINE, round(0.926 * height)),
        )
        draw.text((initial_x, round(0.846 * height)), "100%", fill=SECONDARY, anchor="mm", font=tick_font)
        thickness = max(2, round(7 * scale))
        for name, value, color, y in rows:
            endpoint = round(bar_left + bar_width * value / maximum)
            draw.text((label_x, y), name, fill=SECONDARY, anchor="lm", font=label_font)
            draw.line((bar_left, y, bar_right, y), fill=RULE, width=thickness)
            draw.line((bar_left, y, endpoint, y), fill=color, width=thickness)
            draw.text((value_x, y), f"{value:.1%}", fill=color, anchor="rm", font=number_font)
        tick_length = max(4, round(7 * scale))
        for _, _, _, y in rows:
            draw.line((initial_x, y - tick_length, initial_x, y + tick_length), fill=INK,
                      width=max(1, round(scale)))

        # The outlined point locates the center of the advected tracer pair.
        x, y = parcel[0] + offset, parcel[1]
        outer = max(4, round(7 * scale))
        inner = max(2, round(3 * scale))
        draw.ellipse((x - outer, y - outer, x + outer, y + outer), fill=(13, 27, 42),
                     outline=INK, width=max(1, round(1.5 * scale)))
        draw.ellipse((x - inner, y - inner, x + inner, y + inner), fill=PARCEL_LINE)


def options():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--poster", type=Path)
    parser.add_argument("--poster-time", type=float, default=0.75, help="native solver time")
    parser.add_argument("--probe", type=int, default=9, help="material parcel ID in cauchy_probes.csv")
    parser.add_argument("--seconds-per-unit", type=float, default=450.0, help="model clock seconds per solver unit")
    parser.add_argument("--duration", type=float, default=30.0, help="playback seconds")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--width", type=int, default=1440)
    parser.add_argument("--height", type=int, default=810)
    parser.add_argument("--surface-contrast", action="store_true",
                        help="color both surfaces with the same fixed scalar bands")
    parser.add_argument("--material-stretch", action="store_true",
                        help="compare the measured fields to the stretch of a tracked material line")
    parser.add_argument("--on-ring-vectors", action="store_true",
                        help="draw the tracked material segment and the local field at its marker")
    args = parser.parse_args()
    if not (args.output or args.poster):
        parser.error("provide --output or --poster")
    if args.width < 640 or args.height < 360 or args.width % 2 or args.height % 2 or args.fps < 1:
        parser.error("provide positive FPS and even frame dimensions of at least 640 × 360")
    if not np.isfinite(args.seconds_per_unit) or args.seconds_per_unit <= 0:
        parser.error("seconds-per-unit must be finite and positive")
    if not np.isfinite(args.duration) or args.duration <= 0 or round(args.duration * args.fps) < 2:
        parser.error("the video needs at least two frames")
    if args.on_ring_vectors:
        args.material_stretch = True
    if args.material_stretch:
        args.surface_contrast = True
    return args


def main():
    args = options()
    tubes = BarotropicSnapshots(args.input, with_vorticity=True)
    start, end = tubes.times[0], tubes.times[-1]
    measures, parcel_positions, parcel_density, parcel_vectors = parcel_samples(
        args.input, tubes.times, args.probe, args.material_stretch,
    )
    changes = (measures - 1.0) * 100.0
    stretch_maximum = max(1.08, 1.03 * float(measures.max()))
    limits = (min(float(changes.min()), 0.0) - 3.0, max(float(changes.max()), 0.0) + 3.0)
    moments = (tubes.times - start) / (end - start)
    maximum_strength = max(float(tubes.specific_vorticity.max()), float(tubes.vorticity.max()), 1e-12)
    if args.surface_contrast:
        pooled_strengths = np.concatenate((tubes.specific_vorticity.ravel(), tubes.vorticity.ravel()))
        low, high = np.percentile(pooled_strengths, [3, 97])
        high = max(float(high), float(low) + 1e-12)
    density_span = max(0.01, float(np.max(np.abs(tubes.density_slices - 1.0))))

    width, height = args.width, args.height
    scale = min(width / 1440, height / 810)
    middle = width // 2
    scene_y = round(0.14 * height)
    scene_size = (middle, round(0.64 * height))
    raster_size = tuple(round(1.10 * axis) for axis in scene_size)
    camera, floor = frame_camera(*raster_size, tubes.skins)
    camera.scale *= 1.12
    scene_background = np.array(draw_grid(backdrop(*raster_size), camera, camera.target, floor))

    top = backdrop(width, height)
    draw = ImageDraw.Draw(top)
    for center, name in [(middle // 2, "Specific vorticity   |ω| / ρ"), (middle + middle // 2, "Vorticity   |ω|")]:
        draw.text((center, round(0.083 * height)), name, fill=INK, anchor="mm",
                  font=clock_font(max(14, round(30 * scale))))
    draw.text((middle, round(0.038 * height)), "SIMULATION TIME", fill=SECONDARY, anchor="mb",
              font=clock_font(max(8, round(13 * scale))))
    legend = "Shared surface scale" if args.surface_contrast else "Shared intensity scale"
    draw.text((middle, round(0.128 * height)), legend, fill=SECONDARY, anchor="mm",
              font=clock_font(max(9, round(16 * scale))))
    footer_y = round(0.80 * height)
    footer_title = ("COMPRESSIBLE EULER · SAME MATERIAL MARKER · RELATIVE TO START" if args.material_stretch
                    else "ONE TRACKED PARCEL · CHANGE FROM START")
    if args.on_ring_vectors:
        footer_title = "COMPRESSIBLE EULER · SAME MATERIAL MARKER · ENLARGED LENGTHS RELATIVE TO START"
    draw.text((middle, footer_y), footer_title, fill=SECONDARY, anchor="mm",
              font=clock_font(max(8, round(15 * scale))))
    density_size = round(0.115 * height)
    density_x = middle - density_size // 2
    density_y = round(0.843 * height)
    if args.material_stretch:
        draw.text((middle, round(0.974 * height)),
                  "Same vortex lines in both panels  ·  In constant-density Euler, ω follows the material stretch",
                  fill=SECONDARY, anchor="mm", font=clock_font(max(9, round(15 * scale))))
    else:
        draw.text((middle, density_y + density_size + round(14 * scale)), "Mid-plane density", fill=SECONDARY,
                  anchor="mm", font=clock_font(max(9, round(14 * scale))))
    plot_top, plot_bottom = round(0.886 * height), round(0.950 * height)
    plot_bounds = [
        (round(0.072 * width), plot_top, round(0.385 * width), plot_bottom),
        (round(0.615 * width), plot_top, round(0.928 * width), plot_bottom),
    ]

    def render(time):
        skin = tubes.sample(time)
        vertices = camera.project(skin.reshape(-1, 3))
        normals = normals_at(skin)
        l, r, weight = tubes.interpolation_at(time)
        density = (1.0 - weight) * tubes.density_slices[l] + weight * tubes.density_slices[r]
        if args.surface_contrast:
            white_surface = np.full((len(vertices), 3), 220.0)
            lighting = paint_surface(camera, normals, white_surface, vertices[:, 2])
            lighting = 0.72 + 0.28 * lighting[:, :1] / 255.0
        image = top.copy()
        for panel, fields in enumerate((tubes.specific_vorticity, tubes.vorticity)):
            strength = (1.0 - weight) * fields[l] + weight * fields[r]
            canvas = scene_background.copy()
            if args.surface_contrast:
                rasterize(canvas, vertices, tubes.faces, tubes.shells, lighting,
                          strength, SURFACE_PALETTE, low, high)
            else:
                palette = tubes.colors * (0.48 + 0.72 * (strength / maximum_strength)[:, None])
                colors = paint_surface(camera, normals, palette, vertices[:, 2])
                rasterize(canvas, vertices, tubes.faces, tubes.shells, colors)
            image.paste(Image.fromarray(canvas).resize(scene_size, Image.Resampling.LANCZOS),
                        (panel * middle, scene_y))
        draw = ImageDraw.Draw(image)
        draw.line((middle, scene_y, middle, scene_y + scene_size[1]), fill=RULE, width=max(1, round(scale)))
        draw.text((middle, round(0.078 * height)), simulation_clock(time * args.seconds_per_unit),
                  fill=INK, anchor="mm", font=clock_font(max(14, round(37 * scale)), True))
        if args.surface_contrast:
            draw_surface_scale(draw, middle, round(0.146 * height), scale)
        if args.on_ring_vectors:
            draw_vector_legend(draw, middle, round(0.177 * height), scale)
        if args.material_stretch:
            values = (1.0 - weight) * measures[l] + weight * measures[r]
            position = (1.0 - weight) * parcel_positions[l] + weight * parcel_positions[r]
            relative_density = (1.0 - weight) * parcel_density[l] + weight * parcel_density[r]
            parcel = camera.project(position[None, :])[0, :2] * np.asarray(scene_size) / raster_size
            parcel[1] += scene_y
            draw_material_stretch(draw, width, height, values, stretch_maximum, parcel, relative_density)
            if args.on_ring_vectors:
                vectors = (1.0 - weight) * parcel_vectors[l] + weight * parcel_vectors[r]
                draw_on_ring_vectors(draw, parcel, camera, vectors, values, middle, scale,
                                     np.asarray(scene_size) / raster_size)
        else:
            image.paste(density_inset(density, density_size, density_span), (density_x, density_y))
            prior = tubes.times < time
            current_x = (time - start) / (end - start)
            for panel, bounds in enumerate(plot_bounds):
                current_value = (1.0 - weight) * changes[l, panel] + weight * changes[r, panel]
                draw_parcel_history(draw, moments[prior], changes[prior, panel], current_x, current_value,
                                    bounds, limits, scale)
        return image

    if args.poster:
        if not start <= args.poster_time <= end:
            raise ValueError("The poster time must be inside the saved simulation interval.")
        args.poster.parent.mkdir(parents=True, exist_ok=True)
        render(args.poster_time).save(args.poster)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        process = encoder(args)
        frame_count = round(args.duration * args.fps)
        try:
            for index, time in enumerate(np.linspace(start, end, frame_count), 1):
                process.stdin.write(render(time).tobytes())
                if index % (args.fps * 5) == 0 or index == frame_count:
                    print(f"Rendered {index}/{frame_count} frames", flush=True)
        except BaseException:
            process.kill()
            process.wait()
            raise
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("FFmpeg could not encode the comparison film.")


if __name__ == "__main__":
    main()
