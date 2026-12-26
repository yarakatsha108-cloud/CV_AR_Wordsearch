"""T2: detect, rectify, and segment a framed word search grid."""

import argparse
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

from .T1_Video_Preprocessing import ROOT, TITLE, preprocess_frame, run_live, timed_call


MIN_CELLS = 8
MAX_CELLS = 16
PROFILE_SIZE = 256
CELL_COUNTS = np.arange(MIN_CELLS, MAX_CELLS + 1)
PROFILE_POSITIONS = (np.arange(PROFILE_SIZE) + 0.5) / PROFILE_SIZE
# Each row scores how much ink lands at the centers for a proposed cell count.
CENTER_WEIGHTS = -np.cos(2 * np.pi * CELL_COUNTS[:, None] * PROFILE_POSITIONS)
WINDOW_TITLE = f"{TITLE} | T2 Grid Detection"
WINDOW_SIZE = (1000, 700)
NAVY = (34, 24, 17)
PANEL = (48, 34, 25)
DIVIDER = (68, 51, 40)
WHITE = (247, 241, 233)
MUTED = (190, 173, 156)
CYAN = (246, 208, 68)
EMERALD = (143, 226, 51)
AMBER = (66, 184, 255)
VIOLET = (244, 125, 179)
RED = (116, 113, 255)


def order_corners(points):
    """Return a clockwise cycle starting nearest the normalized top-left."""
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    offsets = points - points.mean(axis=0)
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    cycle = points[np.argsort(angles)]
    normalized = (cycle - cycle.min(axis=0)) / np.maximum(np.ptp(cycle, axis=0), 1)
    start = np.lexsort((cycle[:, 0], normalized.sum(axis=1)))[0]
    return np.roll(cycle, -start, axis=0)


def valid_quad(corners, min_side, min_area):
    edges = np.roll(corners, -1, axis=0) - corners
    lengths = np.linalg.norm(edges, axis=1)
    if lengths.min() < min_side or cv.contourArea(corners) < min_area:
        return False
    following = np.roll(edges, -1, axis=0)
    cross = edges[:, 0] * following[:, 1] - edges[:, 1] * following[:, 0]
    # Positive turns keep the original clockwise winding and exclude near-flat corners.
    return bool(np.all(cross > 0.18 * lengths * np.roll(lengths, -1)))


def find_quadrilaterals(mask):
    height, width = mask.shape
    min_area = max(55 ** 2, height * width * 0.012)
    contours, _ = cv.findContours(mask, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv.contourArea(contour)
        if area < min_area or area > height * width * 0.98:
            continue
        perimeter = cv.arcLength(contour, True)
        for tolerance in (0.012, 0.025):
            polygon = cv.approxPolyDP(contour, tolerance * perimeter, True)
            if len(polygon) != 4 or not cv.isContourConvex(polygon):
                continue
            corners = order_corners(polygon)
            if valid_quad(corners, 48, min_area):
                yield corners
                break


def homography(corners, width, height):
    target = np.float32(((0, 0), (width - 1, 0),
                         (width - 1, height - 1), (0, height - 1)))
    return cv.getPerspectiveTransform(corners, target)


def projection_count(profile):
    """Find the count with the strongest ink peaks near regularly spaced cell centers."""
    mass = profile.sum()
    if mass == 0:
        return None
    scores = (CENTER_WEIGHTS @ profile) / mass
    runner_up, winner = np.argsort(scores)[-2:]
    best = scores[winner]
    if best < 0.22 or best - scores[runner_up] < 0.11:
        return None
    return int(CELL_COUNTS[winner]), best


def score_candidate(mask, corners):
    matrix = homography(corners, PROFILE_SIZE, PROFILE_SIZE)
    square = cv.warpPerspective(mask, matrix, (PROFILE_SIZE, PROFILE_SIZE),
                                flags=cv.INTER_NEAREST)
    # Use a narrow strip at each side so single-pixel contour offsets are tolerated.
    strip = 6
    side_support = min(square[:strip, :].any(axis=0).mean(),
                       square[-strip:, :].any(axis=0).mean(),
                       square[:, :strip].any(axis=1).mean(),
                       square[:, -strip:].any(axis=1).mean())
    if side_support < 0.66:
        return None

    ink = square.copy()
    # Dense runs span the frame or internal cell rulings. Remove them before counting.
    dense = (PROFILE_SIZE - 2 * strip) * 255 * 0.66
    ruled_rows = cv.reduce(square[:, strip:-strip], 1, cv.REDUCE_SUM, dtype=cv.CV_32S).ravel()
    ruled_cols = cv.reduce(square[strip:-strip, :], 0, cv.REDUCE_SUM, dtype=cv.CV_32S).ravel()
    ink[ruled_rows > dense, :] = 0
    ink[:, ruled_cols > dense] = 0
    # Keep the original axis lengths so candidate edges still define the cell phase.
    ink[:3, :] = ink[-3:, :] = ink[:, :3] = ink[:, -3:] = 0
    if not 0.025 <= cv.countNonZero(ink) / ink.size <= 0.42:
        return None

    row_fit = projection_count(cv.reduce(ink, 1, cv.REDUCE_SUM, dtype=cv.CV_32S).ravel())
    col_fit = projection_count(cv.reduce(ink, 0, cv.REDUCE_SUM, dtype=cv.CV_32S).ravel())
    if row_fit is None or col_fit is None:
        return None
    rows, row_score = row_fit
    cols, col_score = col_fit
    ys = np.rint(np.linspace(0, PROFILE_SIZE, rows + 1)).astype(int)
    xs = np.rint(np.linspace(0, PROFILE_SIZE, cols + 1)).astype(int)
    summed = cv.integral(ink)
    totals = (summed[ys[1:, None], xs[None, 1:]] - summed[ys[:-1, None], xs[None, 1:]]
              - summed[ys[1:, None], xs[None, :-1]] + summed[ys[:-1, None], xs[None, :-1]])
    density = totals / (255 * np.diff(ys)[:, None] * np.diff(xs)[None, :])
    filled = (density > 0.022) & (density < 0.58)
    if (filled.mean() < 0.90 or filled.mean(axis=0).min() < 0.72
            or filled.mean(axis=1).min() < 0.72):
        return None
    score = (row_score + col_score) / 2 + 0.25 * filled.mean() + 0.10 * side_support
    return score, rows, cols


def refine_corners(original, corners):
    """Refine the original-frame points while preserving geometry and winding."""
    height, width = original.shape[:2]
    radius = 6
    if (np.any(corners < radius)
            or np.any(corners >= np.array((width, height)) - radius)):
        return corners
    gray = cv.cvtColor(original, cv.COLOR_BGR2GRAY)
    points = corners.reshape(4, 1, 2).copy()
    criteria = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_MAX_ITER, 25, 0.02)
    try:
        cv.cornerSubPix(gray, points, (radius, radius), (-1, -1), criteria)
    except cv.error:
        return corners
    refined = points.reshape(4, 2)
    if (np.isfinite(refined).all() and np.all(refined >= 0)
            and np.all(refined < (width, height))
            and np.linalg.norm(refined - corners, axis=1).max() <= radius
            and valid_quad(refined, 40, cv.contourArea(corners) * 0.90)
            and cv.contourArea(refined) <= cv.contourArea(corners) * 1.10):
        return refined
    return corners


def build_cell_maps(rectified, inverse, rows, cols, cell_size):
    indices = [(row, col) for row in range(rows) for col in range(cols)]
    center_offset = (cell_size - 1) / 2
    centers = np.float32([(col * cell_size + center_offset, row * cell_size + center_offset)
                          for row, col in indices])
    frame_centers = cv.perspectiveTransform(centers.reshape(-1, 1, 2), inverse).reshape(-1, 2)
    cells, neighbors = {}, {}
    for (row, col), center, frame_center in zip(indices, centers, frame_centers):
        x0, y0 = col * cell_size, row * cell_size
        x1, y1 = x0 + cell_size, y0 + cell_size
        adjacent = [(y, x) for y in range(max(0, row - 1), min(rows, row + 2))
                    for x in range(max(0, col - 1), min(cols, col + 2))
                    if (y, x) != (row, col)]
        neighbors[row, col] = adjacent
        cells[row, col] = {
            "row": row, "col": col, "bounds": (x0, y0, x1, y1),
            "image": rectified[y0:y1, x0:x1], "center_rectified": center,
            "center_original": frame_center, "neighbors": adjacent,
        }
    return cells, neighbors


def detect_grid(processed):
    """Accept T1 preprocessing output and return a grid dictionary or None.

    Points use (x, y). The cell and neighbor maps use (row, col) keys.
    Cell bounds are (x0, y0, x1, y1) with exclusive right and bottom edges.
    The forward matrix maps original to rectified pixels, and inverse maps back.
    """
    original = processed["original"]
    mask = processed["thresholded"]
    height, width = mask.shape
    if min(height, width) < 48 or cv.countNonZero(mask) == 0:
        return None

    best = None
    visited = []
    # Use ink contours first. Edges can recover a border fragmented by thresholding.
    for candidate_mask in (mask, None):
        if candidate_mask is None:
            if best is not None:
                break
            candidate_mask = cv.Canny(processed["filtered"], 50, 150)
            candidate_mask = cv.morphologyEx(candidate_mask, cv.MORPH_CLOSE,
                                             np.ones((3, 3), dtype=np.uint8))
        for corners in find_quadrilaterals(candidate_mask):
            if any(np.linalg.norm(seen - corners, axis=1).max() < 1.5 for seen in visited):
                continue
            visited.append(corners)
            evaluation = score_candidate(mask, corners)
            if evaluation is not None and (best is None or evaluation[0] > best[0]):
                best = (*evaluation, corners)
    if best is None:
        return None

    _, rows, cols, corners = best
    frame_height, frame_width = original.shape[:2]
    scale = np.float32((frame_width / width, frame_height / height))
    # The centers of resampled pixels are spaced by the actual per-axis scale.
    corners = refine_corners(original, (corners + 0.5) * scale - 0.5)
    lengths = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    pixels_per_col = (lengths[0] + lengths[2]) / (2 * cols)
    pixels_per_row = (lengths[1] + lengths[3]) / (2 * rows)
    cell_size = int(np.clip(round(np.sqrt(pixels_per_col * pixels_per_row)), 24, 96))
    rect_width, rect_height = cols * cell_size, rows * cell_size
    forward = homography(corners, rect_width, rect_height)
    inverse = np.linalg.inv(forward)
    rectified = cv.warpPerspective(original, forward, (rect_width, rect_height),
                                   flags=cv.INTER_LINEAR)
    cells, neighbors = build_cell_maps(rectified, inverse, rows, cols, cell_size)
    return {
        "corners": corners, "forward_homography": forward, "inverse_homography": inverse,
        "rectified": rectified, "rows": rows, "cols": cols, "cell_size": cell_size,
        "cell_map": cells, "neighbor_map": neighbors,
    }


def process_grid_frame(original, filter_method="gaussian", threshold_method="adaptive"):
    processed = preprocess_frame(original, filter_method, threshold_method)
    processed["grid"], processed["detection_ms"] = timed_call(detect_grid, processed)
    return processed


def draw_frame_outline(preview, corners, original_shape):
    """Draw on the resized preview only, in display pixels."""
    height, width = preview.shape[:2]
    original_h, original_w = original_shape[:2]
    scaled = (corners + 0.5) * (width / original_w, height / original_h) - 0.5
    points = np.rint(scaled).astype(np.int32)
    cv.polylines(preview, [points], True, EMERALD, 2, cv.LINE_AA)
    center = scaled.mean(axis=0)
    for index, (x, y) in enumerate(points, start=1):
        cv.circle(preview, (x, y), 5, NAVY, cv.FILLED, cv.LINE_AA)
        cv.circle(preview, (x, y), 4, AMBER, cv.FILLED, cv.LINE_AA)
        dx = -22 if x < center[0] else 9
        dy = -9 if y < center[1] else 22
        at = (int(np.clip(x + dx, 2, max(2, width - 18))),
              int(np.clip(y + dy, 17, max(17, height - 2))))
        cv.putText(preview, str(index), at, cv.FONT_HERSHEY_SIMPLEX, 0.62, NAVY, 4, cv.LINE_AA)
        cv.putText(preview, str(index), at, cv.FONT_HERSHEY_SIMPLEX, 0.62, AMBER, 1, cv.LINE_AA)


def draw_cell_map(preview, grid):
    """Draw the cell geometry at preview resolution, leaving the crops untouched."""
    height, width = preview.shape[:2]
    step_x, step_y = width / grid["cols"], height / grid["rows"]
    for col in range(1, grid["cols"]):
        x = round(col * step_x)
        cv.line(preview, (x, 0), (x, height - 1), VIOLET, 1, cv.LINE_AA)
    for row in range(1, grid["rows"]):
        y = round(row * step_y)
        cv.line(preview, (0, y), (width - 1, y), VIOLET, 1, cv.LINE_AA)
    for row, col in grid["cell_map"]:
        center = (int((col + 0.5) * step_x), int((row + 0.5) * step_y))
        cv.circle(preview, center, 2, VIOLET, cv.FILLED, cv.LINE_AA)


def make_grid_display(processed, fps, status, debug, message):
    width, height = WINDOW_SIZE
    display = np.empty((height, width, 3), dtype=np.uint8)
    cv.rectangle(display, (0, 0), (width - 1, height - 1), NAVY, cv.FILLED)
    retrying = status.startswith("Retrying")
    grid = processed["grid"] if processed is not None and not retrying else None
    original = processed["original"] if processed is not None else None

    def label(value, x, y, scale=0.54, color=WHITE, thickness=1):
        cv.putText(display, value, (x, y), cv.FONT_HERSHEY_SIMPLEX,
                   scale, color, thickness, cv.LINE_AA)

    def panel(image, x, y, w, h, placeholder="Waiting for frames", *,
              outline=False, cell_overlay=False):
        cv.rectangle(display, (x, y), (x+w-1, y+h-1), PANEL, cv.FILLED)
        if image is None:
            text_width = cv.getTextSize(placeholder, cv.FONT_HERSHEY_SIMPLEX, 0.53, 1)[0][0]
            label(placeholder, x + (w - text_width) // 2, y + h // 2, 0.53, MUTED)
            return
        image_h, image_w = image.shape[:2]
        scale = min(w / image_w, h / image_h)
        size = (max(1, round(image_w * scale)), max(1, round(image_h * scale)))
        interpolation = cv.INTER_NEAREST if image.ndim == 2 else cv.INTER_LINEAR
        preview = cv.resize(image, size, interpolation=interpolation)
        if preview.ndim == 2:
            preview = cv.cvtColor(preview, cv.COLOR_GRAY2BGR)
        if outline and grid is not None:
            draw_frame_outline(preview, grid["corners"], image.shape)
        if cell_overlay:
            draw_cell_map(preview, grid)
        left, top = x + (w - size[0]) // 2, y + (h - size[1]) // 2
        display[top:top + size[1], left:left + size[0]] = preview

    label(TITLE, 20, 33, 0.81, WHITE, 2)
    label("T2 / GRID DETECTION", 20, 58, 0.50, CYAN)
    label("DEBUG VIEW" if debug else "LIVE VIEW", 867, 32, 0.54, CYAN)
    resolution = "--"
    if original is not None:
        resolution = f"{original.shape[1]} x {original.shape[0]}"
    fps_text = f"{fps:.1f} FPS" if fps is not None else "-- FPS"
    label(f"{fps_text}    |    {resolution}", 788, 59, 0.54, CYAN)
    cv.line(display, (20, 70), (980, 70), DIVIDER, 1, cv.LINE_AA)
    if grid is not None:
        grid_status, color = "Grid Detected", EMERALD
        dimensions = f'{grid["rows"]} rows x {grid["cols"]} cols    |    {len(grid["cell_map"])} cells'
        label(dimensions, 185, 97, 0.54, WHITE)
    elif original is not None:
        grid_status, color = "No Grid Detected", RED
    else:
        grid_status, color = "Waiting for frames", MUTED
    cv.circle(display, (25, 91), 4, color, cv.FILLED, cv.LINE_AA)
    label(grid_status, 39, 97, 0.57, color, 2)
    label(status, 788, 97, 0.55, AMBER if status == "Paused" or retrying else MUTED)

    if debug:
        rectified = grid["rectified"] if grid is not None else None
        panels = (
            ("Original / corners", original, 20, 116, EMERALD if grid is not None else MUTED),
            ("Binary preprocessing", processed["thresholded"] if processed else None,
             506, 116, CYAN),
            ("Rectified grid", rectified, 20, 351, WHITE),
            ("Cell boundaries / centers", rectified, 506, 351, VIOLET),
        )
        for index, (title, image, x, y, tint) in enumerate(panels):
            label(title, x, y + 13, 0.52, tint)
            placeholder = "No grid to rectify" if y == 351 else "Waiting for frames"
            panel(image, x, y + 23, 474, 205, placeholder,
                  outline=index == 0, cell_overlay=index == 3)
    else:
        panel(original, 20, 114, 960, 465, outline=True)

    cv.line(display, (20, 597), (980, 597), DIVIDER, 1, cv.LINE_AA)
    if processed is not None:
        stages = "    ".join(f"{name} {ms:.2f} ms"
                             for name, ms in processed["times_ms"].items())
        label(f"Preprocess {sum(processed['times_ms'].values()):.2f} ms", 20, 620, 0.53, CYAN)
        label(stages, 210, 620, 0.46, MUTED)
        label(f"Detection {processed['detection_ms']:.2f} ms", 788, 620, 0.53, CYAN)
    label(message, 20, 647, 0.49, RED if "failed" in message else MUTED)
    cv.line(display, (20, 659), (980, 659), DIVIDER, 1, cv.LINE_AA)
    label("Q  Quit       P  Pause / Resume       S  Save Original       D  Toggle Debug",
          20, 684, 0.55, WHITE)
    return display


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="0", help="Camera index, video path, or image folder")
    parser.add_argument("--snapshots", type=Path, default=ROOT / "snapshots")
    args = parser.parse_args()
    value = args.source
    source = int(value) if value.isascii() and value.isdecimal() else Path(value)
    try:
        run_live(source, "gaussian", "adaptive", args.snapshots,
                 process=process_grid_frame, render=make_grid_display,
                 window_title=WINDOW_TITLE, window_size=WINDOW_SIZE)
    except (OSError, ValueError, cv.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
