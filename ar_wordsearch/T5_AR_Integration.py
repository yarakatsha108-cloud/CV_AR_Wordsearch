"""T5: project the tracked solution onto live video and mask foreground objects."""

import argparse
import json
import sys
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2 as cv
import numpy as np

from .T1_Video_Preprocessing import ROOT, TITLE, read_image, run_live
from .T2_Grid_Detection import (
    AMBER, CYAN, DIVIDER, EMERALD, MUTED, NAVY, PANEL, RED, VIOLET, WHITE,
    draw_frame_outline, homography, process_grid_frame,
)
from .T3_Recognition_Search import EXACT_FOUND, NOT_FOUND, UNCERTAIN_FOUND, load_words, search_words, template_bank
from .T4_Tracking import (
    IDENTITY_CELL, LOST, SEARCH, STATE_COLORS, TRACK, GridTracker, project,
    synthetic_frame, write_performance_clip,
)


WINDOW_SIZE = (1200, 760)
DEFAULT_WORDS = ROOT / "Examples" / "words.txt"
NEARBY = np.ones((3, 3), np.uint8)
BACKGROUND = cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))
OCCLUSION_GAP = cv.getStructuringElement(cv.MORPH_ELLIPSE, (13, 13))
OCCLUSION_MARGIN = cv.getStructuringElement(cv.MORPH_ELLIPSE, (5, 5))


def word_colors(words):
    hue = np.uint8([(29 + 69 * index) % 180 for index in range(len(words))])
    hsv = np.column_stack((hue, np.full_like(hue, 182), np.full_like(hue, 250)))
    colors = cv.cvtColor(hsv[None, :, :], cv.COLOR_HSV2BGR)[0]
    return {word: tuple(map(int, color)) for word, color in zip(words, colors)}


def cell_centers(cells, cell_size):
    """Convert canonical (row, col) indices to (x, y), as in T2."""
    return np.float32(cells).reshape(-1, 2)[:, ::-1] * cell_size + (cell_size - 1) / 2


def overlay_paths(words):
    paths = []
    for word, result in words.items():
        status = result["status"]
        occurrences = (result["exact"] if status == EXACT_FOUND else
                       result["tolerant"] if status == UNCERTAIN_FOUND else ())
        paths.append((word, status, tuple(tuple(item["cells"]) for item in occurrences)))
    return tuple(paths)


def build_overlay(grid, paths, colors):
    """Paint rounded strokes into a premultiplied BGR + alpha raster."""
    size = grid["cell_size"]
    shape = grid["rows"] * size, grid["cols"] * size
    alpha = np.zeros(shape, np.float32)
    color = np.zeros((*shape, 3), np.float32)
    thickness = max(3, round(size * 0.42))
    for word, status, occurrences in paths:
        if not occurrences:
            continue
        stroke = np.zeros(shape, np.uint8)
        for path in occurrences:
            points = np.int32(np.rint(cell_centers(path, size)))
            if len(points) > 1:
                cv.polylines(stroke, [points], False, 255, thickness, cv.LINE_AA)
            for point in (points[0], points[-1]):
                cv.circle(stroke, point, thickness // 2, 255, cv.FILLED, cv.LINE_AA)
        opacity = np.float32(0.35 if status == EXACT_FOUND else 0.19)
        weight = stroke.astype(np.float32) * (opacity / 255)
        color = color * (1 - weight[..., None]) + weight[..., None] * np.float32(colors[word])
        alpha = alpha * (1 - weight) + weight
    # Keep letters readable at intersections with several overlapping words.
    color *= np.minimum(1, 0.60 / np.maximum(alpha, 1e-6))[..., None]
    return np.uint8(np.rint(np.dstack((color, np.minimum(alpha, 0.60) * 255))))


def blend_projection(frame, overlay, grid, blocked=None, mask_to_frame=None):
    """Warp premultiplied color and alpha together. Blend only the grid's frame ROI."""
    x, y, w, h = cv.boundingRect(grid["corners"])
    height, width = frame.shape[:2]
    left, top = max(x - 1, 0), max(y - 1, 0)
    right, bottom = min(x + w + 1, width), min(y + h + 1, height)
    shift = np.float64(((1, 0, -left), (0, 1, -top), (0, 0, 1)))
    size = right - left, bottom - top
    layer = cv.warpPerspective(overlay, shift @ grid["inverse_homography"], size)
    if blocked is not None and cv.countNonZero(blocked):
        covered = cv.warpPerspective(blocked, shift @ mask_to_frame, size, flags=cv.INTER_NEAREST,
                                     borderValue=255)
        layer[covered != 0] = 0
    alpha = layer[:, :, 3].copy()
    visible = frame.copy()
    roi = frame[top:bottom, left:right]
    background = cv.cvtColor(cv.bitwise_not(alpha), cv.COLOR_GRAY2BGR)
    foreground = cv.cvtColor(layer, cv.COLOR_BGRA2BGR)
    visible[top:bottom, left:right] = cv.add(cv.multiply(roi, background, scale=1 / 255), foreground)
    return visible, (left, top, alpha)


def normalized_appearance(rectified):
    gray, red, blue = cv.split(cv.cvtColor(rectified, cv.COLOR_BGR2YCrCb))
    gray = cv.divide(gray, np.maximum(cv.dilate(gray, BACKGROUND), 1), scale=255)
    return gray, red, blue


def reference_appearance(rectified, visible):
    channels = normalized_appearance(rectified)
    return tuple((cv.erode(channel, NEARBY), cv.dilate(channel, NEARBY)) for channel in channels), visible.copy()


def occlusion_mask(rectified, reference, visible):
    """Combine T4's cell visibility with local luminance and chroma differences."""
    ranges, trusted = reference
    blocked = np.zeros(rectified.shape[:2], np.uint8)
    for channel, (low, high), tolerance in zip(normalized_appearance(rectified), ranges, (43, 16, 16)):
        unusual = (cv.subtract(low, channel) > tolerance) | (cv.subtract(channel, high) > tolerance)
        blocked[unusual] = 255
    blocked |= np.repeat(np.repeat(np.uint8(~(visible & trusted)) * 255, IDENTITY_CELL, axis=0),
                         IDENTITY_CELL, axis=1)
    if cv.countNonZero(blocked):
        blocked = cv.dilate(blocked, NEARBY)
        # A thin pen can be indistinguishable from dark ink where the two cross.
        # Close short gaps in the foreground and guard its edges before projection.
        blocked = cv.morphologyEx(blocked, cv.MORPH_CLOSE, OCCLUSION_GAP)
        blocked = cv.dilate(blocked, OCCLUSION_MARGIN)
    return blocked


class ARSolver:
    """Own the reference and transparent overlay for the puzzle tracked by T4."""

    def __init__(self, words, mirror=False):
        self.tracker = GridTracker(words)
        self.colors = word_colors(words)
        self.mirror = mirror
        self.overlay = self.overlay_key = self.reference = None
        self.counts = {"overlay_rebuilds": 0, "projection_calls": 0}

    def reset(self, previous=None):
        self.tracker.clear(SEARCH)
        self.tracker.next_detection = self.tracker.counts["frames"] + 1
        self.overlay = self.overlay_key = self.reference = None
        if previous is None:
            return None
        return {"original": previous["original"], "frame": previous["frame"], "state": SEARCH,
                "grid": None, "solution": None, "detail": "Looking for a framed puzzle",
                "counts": self.tracker.counts.copy(), "ar_counts": self.counts.copy(),
                "colors": self.colors, "times": {}}

    def process(self, original, filter_method="gaussian", threshold_method="adaptive"):
        frame = cv.flip(original, 1) if self.mirror else original
        update = self.tracker.process(frame, filter_method, threshold_method)
        update.update(original=original, frame=frame, colors=self.colors)
        grid, solution = update["grid"], update["solution"]
        if grid is None:
            self.overlay = self.overlay_key = self.reference = None
        visible = update["visible"]
        if grid is not None and visible is not None and self.tracker.changed_frames == 0:
            if solution is not None or (self.reference is None and "Read" in update["times"]):
                start = perf_counter()
                size = grid["cols"] * IDENTITY_CELL, grid["rows"] * IDENTITY_CELL
                # Mask pixels follow the measured surface. The word strokes use the smoothed pose.
                mask_forward = homography(self.tracker.raw_corners, *size)
                rectified = cv.warpPerspective(frame, mask_forward, size)
                if self.reference is None and visible.mean() >= 0.97:
                    self.reference = reference_appearance(rectified, visible)
                if self.reference is not None:
                    update["blocked"] = occlusion_mask(rectified, self.reference, visible)
                update["times"]["Mask"] = (perf_counter() - start) * 1000

        if grid is not None and solution is not None:
            paths = overlay_paths(solution["words"])
            palette = tuple(self.colors.items())
            key = grid["rows"], grid["cols"], grid["cell_size"], paths, palette
            if key != self.overlay_key:
                start = perf_counter()
                self.overlay = build_overlay(grid, paths, self.colors)
                self.overlay_key = key
                self.counts["overlay_rebuilds"] += 1
                update["times"]["Build"] = (perf_counter() - start) * 1000
            update["overlay"] = self.overlay
            blocked = update.get("blocked")
            if blocked is not None and cv.countNonZero(blocked) < blocked.size and any(p[2] for p in paths):
                start = perf_counter()
                update["projected"], update["projection_alpha"] = blend_projection(
                    frame, self.overlay, grid, blocked, np.linalg.inv(mask_forward))
                self.counts["projection_calls"] += 1
                update["times"]["Project"] = (perf_counter() - start) * 1000
        update["ar_counts"] = self.counts.copy()
        return update


def make_final_display(update, fps, status, debug, message):
    start = perf_counter()
    width, height = WINDOW_SIZE
    display = np.full((height, width, 3), NAVY, np.uint8)
    retrying = status.startswith("Retrying")
    frame = update["frame"] if update else None
    grid = update["grid"] if update and not retrying else None
    solution = update["solution"] if update and not retrying else None
    state = LOST if retrying else update["state"] if update else SEARCH
    accent = STATE_COLORS[state]
    projected = update.get("projected", frame) if update and not retrying else frame
    face = cv.FONT_HERSHEY_SIMPLEX

    def label(value, x, y, scale=0.52, color=WHITE, stroke=1, limit=1150):
        if cv.getTextSize(value, face, scale, stroke)[0][0] > limit:
            while value and cv.getTextSize(value + "...", face, scale, stroke)[0][0] > limit:
                value = value[:-1]
            value += "..."
        cv.putText(display, value, (x, y), face, scale, color, stroke, cv.LINE_AA)

    def picture(image, x, y, w, h, placeholder, tracking=False):
        display[y:y+h, x:x+w] = PANEL
        if image is None:
            label(placeholder, x + 12, y + h // 2, color=MUTED, limit=w - 24)
            return
        ih, iw = image.shape[:2]
        scale = min(w / iw, h / ih)
        pw, ph = max(1, round(iw * scale)), max(1, round(ih * scale))
        preview = cv.resize(image, (pw, ph), interpolation=cv.INTER_AREA if scale < 0.7 else cv.INTER_LINEAR)
        if preview.ndim == 2:
            preview = cv.cvtColor(preview, cv.COLOR_GRAY2BGR)
        if tracking and grid:
            draw_frame_outline(preview, grid["corners"], image.shape)
            if update.get("points") is not None:
                points = (update["points"] + 0.5) * np.float32((pw / iw, ph / ih)) - 0.5
                for point in np.int32(np.rint(points)):
                    cv.circle(preview, point, 2, EMERALD, cv.FILLED)
        left, top = x + (w - pw) // 2, y + (h - ph) // 2
        display[top:top+ph, left:left+pw] = preview

    fps_text = f"{fps:.1f} FPS" if fps is not None else "-- FPS"
    resolution = f"{frame.shape[1]} x {frame.shape[0]}" if frame is not None else "--"
    label("AR Word Search Solver", 20, 33, 0.83, WHITE, 2)
    view_label = ("PAUSED / DEBUG" if status == "Paused" else "DEBUG VIEW") if debug else status
    label(view_label, 678, 32, color=AMBER if status == "Paused" else CYAN,
          limit=220)
    label(f"{fps_text}   |   {resolution}", 925, 32, 0.53, CYAN, limit=255)
    label(state, 20, 61, 0.57, accent, 2)
    size_text = f'{grid["rows"]} x {grid["cols"]} grid' if grid else "Grid pending"
    label(size_text, 128, 61, color=MUTED)
    if solution:
        values = [result["status"] for result in solution["words"].values()]
        summary = (f"{values.count(EXACT_FOUND)} found   /   "
                   f"{values.count(UNCERTAIN_FOUND)} uncertain   /   {values.count(NOT_FOUND)} missing")
        label(summary, 300, 61, color=VIOLET, limit=400)
        if "projected" not in update and (EXACT_FOUND in values or UNCERTAIN_FOUND in values):
            label("Overlay waiting for a clear view", 770, 61, 0.49, AMBER, limit=410)
    else:
        detail = status if retrying else update["detail"] if update else "Waiting for input"
        label(detail, 300, 61, 0.49, accent, limit=860)

    cv.line(display, (20, 72), (1180, 72), DIVIDER, 1)
    if debug:
        canonical = mask = rectified = None
        if grid:
            w, h = grid["cols"] * IDENTITY_CELL, grid["rows"] * IDENTITY_CELL
            rectified = cv.warpPerspective(frame, homography(grid["corners"], w, h), (w, h))
            if "blocked" in update:
                mask = np.full((h, w, 3), PANEL, np.uint8)
                mask[update["blocked"] != 0] = AMBER
            if "overlay" in update:
                overlay = update["overlay"]
                premultiplied = cv.cvtColor(overlay, cv.COLOR_BGRA2BGR)
                bg = cv.cvtColor(cv.bitwise_not(overlay[:, :, 3].copy()), cv.COLOR_GRAY2BGR)
                backdrop = np.full(premultiplied.shape, (85, 71, 58), np.uint8)
                canonical = cv.add(cv.multiply(bg, backdrop, scale=1 / 255), premultiplied)
        tiles = (("Source / tracking points", frame, "Waiting for input", CYAN),
                 ("Rectified grid", rectified, "No validated grid", CYAN),
                 ("Recognized matrix", solution["preview"] if solution else None, "Reading pending", VIOLET),
                 ("Canonical AR layer", canonical, "Overlay pending", VIOLET),
                 ("Occlusion mask / amber is hidden", mask, "Visibility unavailable", AMBER),
                 ("Projected result", projected, "Waiting for input", EMERALD))
        for i, (caption, image, placeholder, color) in enumerate(tiles):
            x, y = 20 + (i % 3) * 392, 84 + (i // 3) * 261
            label(caption, x, y + 15, color=color, limit=376)
            picture(image, x, y + 26, 376, 222, placeholder, tracking=i == 0)
        if update:
            counts, ar_counts = update["counts"], update["ar_counts"]
            ratio = f'{100 * update["inlier_ratio"]:.0f}%' if "inlier_ratio" in update else "--"
            error = f'{update["error"]:.2f} px' if "error" in update else "--"
            label(f'Inliers {update.get("inliers", 0)} ({ratio})   /   Reprojection {error}   /   '
                  f'Detections {counts["detections"]}   /   Reads {counts["recognitions"]}   /   '
                  f'AR rebuilds {ar_counts["overlay_rebuilds"]}   /   Projections {ar_counts["projection_calls"]}',
                  20, 628, 0.48, CYAN)
    else:
        picture(projected, 20, 82, 1160, 614, "Waiting for video")
        if solution:
            slots = list(solution["words"].items())
            cols = min(5, max(1, len(slots)))
            slot_width = 1136 // cols
            rows = min(2, (len(slots) + cols - 1) // cols)
            bar_top = 696 - (16 + 32 * rows)
            bar = display[bar_top:696, 20:1180]
            bar[:] = cv.addWeighted(bar, 0.15, np.full_like(bar, NAVY), 0.85, 0)
            for i, (word, result) in enumerate(slots[:2 * cols]):
                x, y = 36 + (i % cols) * slot_width, bar_top + 26 + (i // cols) * 32
                match = result["status"]
                color = RED if match == NOT_FOUND else update["colors"][word]
                tag = {EXACT_FOUND: "Found", UNCERTAIN_FOUND: "Uncertain", NOT_FOUND: "Missing"}[match]
                cv.circle(display, (x, y - 5), 4, color, cv.FILLED, cv.LINE_AA)
                label(word, x + 12, y, 0.50, color, limit=slot_width - 92)
                label(tag, x + slot_width - 76, y, 0.40, color if match != EXACT_FOUND else MUTED)
            if len(slots) > 2 * cols:
                label(f"+{len(slots) - 2 * cols} more", 1084, bar_top - 8, 0.40, WHITE)

    if update:
        times = update["times"]
        times["Render"] = (perf_counter() - start) * 1000
        if debug:
            stages = "   ".join(f"{key} {times[key]:.2f} ms" if key in times else f"{key} skipped"
                               for key in ("Detect", "Pose", "Read", "Build", "Mask", "Project", "Render"))
            label(stages, 20, 655, 0.46, MUTED)
    if message:
        label(message, 20, 719, 0.45, AMBER if "failed" in message else MUTED)
    cv.line(display, (20, 728), (1180, 728), DIVIDER, 1)
    label("Q  Quit      P  Pause / Resume      S  Save Original      D  Debug      R  Reset", 20, 749,
          0.50, MUTED)
    return display


def benchmark(board, words, folder):
    video = folder / "stable_720p.avi"
    frames, stable_start = write_performance_clip(board, video)
    solver = ARSolver(words)
    samples = []

    def record(update, fps):
        samples.append((fps, update["times"], "projected" in update))

    run_live(video, "gaussian", "adaptive", folder, process=solver.process, render=make_final_display,
             window_title=f"{TITLE} | 720p benchmark", window_size=WINDOW_SIZE, on_frame=record)
    if len(samples) != frames:
        raise OSError(f"Benchmark expected {frames} frames and received {len(samples)}.")
    stable = samples[stable_start:]

    def elapsed(key):
        times = [stages[key] for _, stages, _ in samples if key in stages]
        return round(median(times), 3) if times else None

    return {"source": "T4 generated MJPG clip", "resolution": [1280, 720], "source_fps": 30,
            "mode": "HighGUI display, decode, processing, rendering and event wait",
            "stable_interval_1_based": [stable_start + 1, frames],
            "stable_frames": len(stable), "stable_projected_frames": sum(ar for _, _, ar in stable),
            "stable_overlay_rebuilds": sum("Build" in stages for _, stages, _ in stable),
            "overall_median_display_fps": round(median(fps for fps, _, _ in samples if fps is not None), 2),
            "stable_median_display_fps": round(median(fps for fps, _, _ in stable), 2),
            "stable_detection_percent": round(100 * sum("Detect" in stages for _, stages, _ in stable) / len(stable), 2),
            "median_ms_when_run": {stage: elapsed(stage) for stage in (
                "Pose", "Detect", "Read", "Build", "Mask", "Project", "Render")},
            "tracker_counts": solver.tracker.counts, "ar_counts": solver.counts}


def projected_alpha(update):
    """Expand a recorded projection ROI for measurement against known masks."""
    alpha = np.zeros(update["frame"].shape[:2], np.uint8)
    if "projection_alpha" in update:
        x, y, tile = update["projection_alpha"]
        h, w = tile.shape
        alpha[y:y+h, x:x+w] = tile
    return alpha


def exact_paths(results):
    return {word: {tuple(item["cells"]) for item in result["exact"]}
            for word, result in results.items() if result["status"] == EXACT_FOUND}


def expected_words(truth, words):
    cells = np.array([[{"letter": letter, "quality": "confident"} for letter in row] for row in truth])
    return search_words(cells, words, max_substitutions=0)


def alignment(update, corners):
    """Compare a tracked pose and its strokes to independently generated camera corners."""
    grid, solution = update["grid"], update["solution"]
    if grid is None or solution is None:
        return None
    size = grid["cell_size"]
    expected_inverse = np.linalg.inv(homography(corners, grid["cols"] * size, grid["rows"] * size))
    pixels = cell_centers(sorted({cell for paths in exact_paths(solution["words"]).values()
                                  for path in paths for cell in path}), size)
    actual_pixels = project(pixels, grid["inverse_homography"]) if len(pixels) else pixels
    expected_pixels = project(pixels, expected_inverse) if len(pixels) else pixels
    alpha = projected_alpha(update)
    x, y = np.int32(np.rint(expected_pixels)).T
    on_frame = (x >= 0) & (x < alpha.shape[1]) & (y >= 0) & (y < alpha.shape[0])
    return {"corner_rms_px": float(np.sqrt(np.mean(np.sum((grid["corners"] - corners) ** 2, axis=1)))),
            "cell_center_squared_error": np.sum((actual_pixels - expected_pixels) ** 2, axis=1).tolist(),
            "centers_highlighted": int(np.count_nonzero(alpha[y[on_frame], x[on_frame]] >= 24)),
            "centers_checked": len(pixels)}


def settle(solver, frame, count=10):
    for _ in range(count):
        update = solver.process(frame)
    return update


def alignment_experiment(board, truth, words, *, size, moving=False):
    frame, corners = synthetic_frame(board, size=size)
    solver = ARSolver(words)
    result = settle(solver, frame)
    samples = [alignment(result, corners)]
    if moving:
        for i in range(1, 25):
            frame, corners = synthetic_frame(board, size=size - 3 * i, rotation=4 * i,
                                              tilt=i, offset=(i, -i // 3))
            samples.append(alignment(solver.process(frame), corners))
    valid = [item for item in samples if item is not None]
    errors = [item["corner_rms_px"] for item in valid]
    center_errors = [error for item in valid for error in item["cell_center_squared_error"]]
    solution = result["solution"]
    results = solution["words"] if solution else {}
    return {"shape": [len(truth), len(truth[0])], "pose_samples": len(samples), "valid_samples": len(valid),
            "corner_rms_median_px": round(median(errors), 3) if errors else None,
            "corner_rms_max_px": round(max(errors), 3) if errors else None,
            "cell_center_rms_px": round(float(np.sqrt(np.mean(center_errors))), 3) if center_errors else None,
            "centers_highlighted": sum(item["centers_highlighted"] for item in valid),
            "centers_checked": sum(item["centers_checked"] for item in valid),
            "ground_truth_exact_paths_match": exact_paths(results) == exact_paths(expected_words(truth, words)),
            "statuses": {word: value["status"] for word, value in results.items()}}


def occlusion_experiment(board, words, output):
    solver = ARSolver(words)
    frame, corners = synthetic_frame(board)
    clean = settle(solver, frame)
    clean_alpha = projected_alpha(clean) != 0
    height, width = board.shape[:2]
    matrix = np.linalg.inv(homography(corners, width, height))
    rect_mask = np.zeros((height, width), np.uint8)
    rect_mask[:height // 2, :width // 2] = 255
    quarter, _ = synthetic_frame(board, occlude=True)
    pen_mask = np.zeros_like(rect_mask)
    cv.line(pen_mask, (width // 12, height // 2), (11 * width // 12, height // 3), 255,
            max(3, height // 70))
    pen_board = board.copy()
    pen_board[pen_mask != 0] = (28, 29, 30)
    pen, _ = synthetic_frame(pen_board)

    results = {}
    for name, image, mask in (("quarter_grid", quarter, rect_mask), ("thin_pen", pen, pen_mask)):
        known = cv.warpPerspective(mask, matrix, (1280, 720), flags=cv.INTER_NEAREST) != 0
        covered = solver.process(image)
        alpha = projected_alpha(covered) != 0
        displayed = covered.get("projected", image)
        restored = settle(solver, frame, count=4)
        restored_alpha = projected_alpha(restored) != 0
        restored_percent = 100 * np.count_nonzero(restored_alpha & clean_alpha) / max(np.count_nonzero(clean_alpha), 1)
        potential_outside = np.count_nonzero(clean_alpha & ~known)
        results[name] = {"state": covered["state"], "cached_solution_reused": covered["solution"] is clean["solution"],
                         "covered_pixels": int(np.count_nonzero(known)),
                         "clean_overlay_pixels_in_covered_area": int(np.count_nonzero(clean_alpha & known)),
                         "alpha_leak_pixels": int(np.count_nonzero(alpha & known)),
                         "changed_video_pixels_in_covered_area": int(np.count_nonzero(
                             np.any(displayed != image, axis=2) & known)),
                         "visible_clean_overlay_retained_percent": round(
                             100 * np.count_nonzero(alpha & clean_alpha & ~known) / max(potential_outside, 1), 2),
                         "restored_clean_overlay_percent_after_four_frames": round(restored_percent, 2),
                         "overlay_restored": restored_percent >= 98 and "projected" in restored}
        if name == "quarter_grid":
            x, y, w, h = cv.boundingRect(corners)
            panels = [item[y-14:y+h+14, x-14:x+w+14] for item in (clean.get("projected", frame), displayed)]
            diagram = np.full((h + 74, 2 * (w + 28) + 60, 3), NAVY, np.uint8)
            for i, (panel, title) in enumerate(zip(panels, ("Uncovered puzzle", "Synthetic cover / 25% of grid"))):
                left = 20 + i * (w + 48)
                cv.putText(diagram, title, (left, 29), cv.FONT_HERSHEY_SIMPLEX, 0.63, WHITE, 1, cv.LINE_AA)
                diagram[42:42+panel.shape[0], left:left+panel.shape[1]] = panel
            if not cv.imwrite(str(output), diagram):
                raise OSError(f"Could not save {output}")
    return results


def lifecycle_experiment(board, words):
    frame, _ = synthetic_frame(board)
    solver = ARSolver(words)
    first = settle(solver, frame)
    counts = solver.counts.copy()
    lost = solver.process(np.full_like(frame, 217))
    reacquired = settle(solver, frame)
    # Keep the same dimensions, border and font, but distribute different glyphs across the page.
    size = board.shape[0] // first["grid"]["rows"]
    rows, cols = first["grid"]["rows"], first["grid"]["cols"]
    cells = board.reshape(rows, size, cols, size, 3).transpose(0, 2, 1, 3, 4)
    shuffled = cells.copy()
    inset = max(5, size // 10)
    perm = np.random.default_rng(17).permutation(rows * cols)[:round(0.65 * rows * cols)]
    for dest, src in zip(perm, np.roll(perm, 1)):
        r, c = divmod(int(dest), cols)
        sr, sc = divmod(int(src), cols)
        shuffled[r, c, inset:-inset, inset:-inset] = cells[sr, sc, inset:-inset, inset:-inset]
    new_frame, _ = synthetic_frame(shuffled.transpose(0, 2, 1, 3, 4).reshape(board.shape))
    replacement = []
    for _ in range(14):
        update = solver.process(new_frame)
        replacement.append({"state": update["state"], "detail": update["detail"],
                            "old_solution": update["solution"] is reacquired["solution"],
                            "projected": "projected" in update})
    reset = solver.reset(update)
    again = settle(solver, frame)
    mirrored = settle(ARSolver(words, mirror=True), cv.flip(frame, 1))
    return {"initial_overlay_rebuilds": counts["overlay_rebuilds"], "initial_projections": counts["projection_calls"],
            "loss_clears_projection": lost["state"] == LOST and "projected" not in lost,
            "reacquired_projection": "projected" in reacquired,
            "same_size_replacement_events": replacement[:4],
            "replacement_new_solution": update["solution"] is not None and update["solution"] is not reacquired["solution"],
            "reset_clears_projection": reset["state"] == SEARCH and "overlay" not in reset and reset["solution"] is None,
            "after_reset_projection": "projected" in again,
            "mirror_original_preserved": bool(np.array_equal(mirrored["original"], cv.flip(frame, 1))),
            "mirror_projection_matches": "projected" in first and "projected" in mirrored
            and bool(np.array_equal(mirrored["projected"], first["projected"]))}


def run_experiments(words):
    labels = json.loads((ROOT / "T3_ground_truth.json").read_text(encoding="utf-8"))
    paths = "Examples/example_1.png", "Examples/example_2.jpg"
    first, second = [process_grid_frame(read_image(ROOT / path))["grid"]["rectified"] for path in paths]
    with TemporaryDirectory(prefix="wordsearch-t5-") as temporary:
        performance = benchmark(first, words, Path(temporary))
    second_truth = labels[paths[1]]
    row_height = second.shape[0] // len(second_truth)
    rectangular = second[:-2*row_height].copy()
    border = max(3, row_height // 12)
    rectangular[-border:] = second[-border:]
    output = ROOT / "T5_evaluation.json"
    figure = ROOT / "T5_occlusion_comparison.png"
    report = {"python": sys.version.split()[0], "opencv_python": version("opencv-python"), "numpy": np.__version__,
              "performance": performance,
              "alignment": {"example_1_motion": alignment_experiment(first, labels[paths[0]], words, size=420, moving=True),
                            "example_2": alignment_experiment(second, second_truth, words, size=550),
                            "rectangular_motion": alignment_experiment(rectangular, second_truth[:-2], words,
                                                                       size=420, moving=True)},
              "synthetic_occlusion": occlusion_experiment(first, words, figure),
              "lifecycle": lifecycle_experiment(first, words)}
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {output} and {figure}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", help="Camera index, video file or image directory (default: 0)")
    mode.add_argument("--experiments", action="store_true", help="Run the final HighGUI and synthetic evaluation")
    parser.add_argument("--words", type=Path, default=DEFAULT_WORDS, help="One English target word per line")
    parser.add_argument("--mirror", action="store_true", help="Correct an already horizontally mirrored input")
    args = parser.parse_args(argv)
    try:
        words_path = DEFAULT_WORDS if args.words == Path("words.txt") and not args.words.exists() else args.words
        words = load_words(words_path)
        template_bank()
        if args.experiments:
            run_experiments(words)
        else:
            value = args.source if args.source is not None else "0"
            source = int(value) if value.isascii() and value.isdecimal() else Path(value)
            solver = ARSolver(words, args.mirror)
            run_live(source, "gaussian", "adaptive", ROOT / "snapshots", process=solver.process,
                     render=make_final_display, window_title=TITLE, window_size=WINDOW_SIZE, on_reset=solver.reset)
    except (OSError, ValueError, cv.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

