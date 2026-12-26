"""T4: acquire, read once across clear frames, and track a planar word grid."""

import argparse
import json
import sys
from collections import Counter
from functools import partial
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2 as cv
import numpy as np

from .T1_Video_Preprocessing import ROOT, TITLE, read_image, run_live, threshold_image
from .T2_Grid_Detection import (
    AMBER, CYAN, DIVIDER, EMERALD, MUTED, NAVY, PANEL, RED, VIOLET, WHITE,
    build_cell_maps, homography, process_grid_frame, valid_quad,
)
from .T3_Recognition_Search import (
    EXACT_FOUND, MIN_CONFIDENCE, MIN_MARGIN, NOT_FOUND, UNCERTAIN_FOUND, load_words, recognize_grid_cells,
    search_words, solve_grid, template_bank,
)


SEARCH, LOCK, READ, TRACK, LOST = "SEARCH", "LOCK", "READ", "TRACK", "LOST"
STATE_COLORS = {SEARCH: CYAN, LOCK: AMBER, READ: VIOLET, TRACK: EMERALD, LOST: RED}
WINDOW_SIZE = (1180, 760)
WINDOW_TITLE = f"{TITLE} | T4 Tracking"
IDENTITY_CELL = 20
MIN_MATCHES = 12
REPLACEMENT_FRAMES = 3
SEARCH_INTERVAL = 4


def project(points, matrix):
    return cv.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), matrix).reshape(-1, 2)


def tracking_gray(frame):
    height, width = frame.shape[:2]
    scale = min(1, 800 / max(height, width))
    size = max(1, round(width * scale)), max(1, round(height * scale))
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    if size != (width, height):
        gray = cv.resize(gray, size, interpolation=cv.INTER_AREA)
    return gray, np.float32(size) / np.float32((width, height))


def cell_tiles(image, rows, cols):
    return image.reshape(rows, IDENTITY_CELL, cols, IDENTITY_CELL).swapaxes(1, 2)[:, :, 3:-3, 3:-3]


def appearance(gray, corners, rows, cols):
    """Measure sharpness and letter ink in a small, aligned grid image."""
    size = cols * IDENTITY_CELL, rows * IDENTITY_CELL
    rect = cv.warpPerspective(gray, homography(corners, *size), size)
    lap = cell_tiles(cv.Laplacian(rect, cv.CV_32F), rows, cols)
    sharpness = float(np.median(lap.var(axis=(2, 3))))
    ink = threshold_image(rect, "adaptive")
    nearby_ink = cv.dilate(ink, np.ones((3, 3), np.uint8))
    bands = ink[:4], ink[-4:], ink[:, :4].T, ink[:, -4:].T
    border = np.array([band[:, 4:-4].any(axis=0).mean() for band in bands])
    return sharpness, cell_tiles(ink, rows, cols) != 0, cell_tiles(nearby_ink, rows, cols) != 0, border


def compare_ink(reference, current):
    """Allow one pixel of registration error and distinguish covered from changed cells."""
    _, old, old_nearby, _ = reference
    _, new, new_nearby, _ = current
    old_mass = old.sum(axis=(2, 3))
    new_mass = new.sum(axis=(2, 3))
    plausible = (new_mass >= np.maximum(5, 0.38 * old_mass)) & (
        new_mass <= np.maximum(18, 2.1 * old_mass))
    different = ((old & ~new_nearby).sum(axis=(2, 3)) + (new & ~old_nearby).sum(axis=(2, 3)))
    different = different > 0.19 * np.maximum(1, old_mass + new_mass)
    changed = plausible & different
    visible = plausible & ~different
    height, width = new_mass.shape
    top, left = height // 2, width // 2
    spread = sum(tile.mean() >= 0.18 for tile in (
        changed[:top, :left], changed[:top, left:], changed[top:, :left], changed[top:, left:]))
    return visible, float(changed.mean()), spread


def vote_cells(observations):
    """Vote in acquisition cell order and keep the best original record for the winner."""
    cells = np.empty(observations[0].shape, dtype=object)
    for index in np.ndindex(cells.shape):
        votes = [reading[index] for reading in observations if reading[index]["letter"] != "?"]
        counts = Counter(cell["letter"] for cell in votes)
        if counts:
            letter = max(counts, key=lambda value: (counts[value], sum(
                cell["score"] for cell in votes if cell["letter"] == value)))
            if counts[letter] > len(observations) / 2:
                best = max((cell for cell in votes if cell["letter"] == letter),
                           key=lambda cell: (cell["quality"] == "confident", cell["score"]))
                cells[index] = {**best, "votes": counts[letter]}
                continue
        cells[index] = {"letter": "?", "score": 0.0, "margin": 0.0, "quality": "unknown",
                        "candidates": [], "normalized": None, "votes": 0}
    return cells


def letters(cells):
    return np.array([[cell["letter"] for cell in row] for row in cells])


def matrix_preview(cells):
    step = 32
    rows, cols = cells.shape
    image = np.full((rows * step, cols * step, 3), PANEL, np.uint8)
    colors = {"confident": WHITE, "uncertain": AMBER, "unknown": RED}
    for (row, col), cell in np.ndenumerate(cells):
        y, x = row * step, col * step
        image[y + 1:y + step, x + 1:x + step] = (68, 48, 36)
        cv.putText(image, cell["letter"], (x + 8, y + 23), cv.FONT_HERSHEY_SIMPLEX,
                   0.62, colors[cell["quality"]], 1, cv.LINE_AA)
    return image


class GridTracker:
    """Track against fixed ORB anchors and keep cell indices from the first T2 warp."""

    def __init__(self, words, lock_frames=2, vote_frames=3, min_sharpness=35.0):
        self.words = words
        self.lock_frames = lock_frames
        self.vote_frames = vote_frames
        self.min_sharpness = min_sharpness
        self.orb = cv.ORB_create(nfeatures=480, nlevels=6, edgeThreshold=12, fastThreshold=12)
        self.matcher = cv.BFMatcher(cv.NORM_HAMMING)
        self.counts = dict.fromkeys(("frames", "detections", "detected", "tracking_attempts",
                                     "tracked", "recognitions", "word_search_calls",
                                     "word_updates", "stable_frames", "stable_detections",
                                     "losses", "replacements"), 0)
        self.next_detection = 1
        self.clear(SEARCH)

    def clear(self, state):
        self.state = state
        self.grid = self.solution = self.first_read = None
        self.anchor_points = self.anchor_desc = self.anchor_corners = None
        self.anchor_appearance = self.raw_corners = None
        self.frame_shape = None
        self.steady = self.changed_frames = 0
        self.votes = []

    def lose(self, update, reason):
        self.counts["losses"] += 1
        self.clear(LOST)
        self.next_detection = self.counts["frames"] + 1
        update["detail"] = reason

    def acquire(self, frame, gray, scale, filter_method, threshold_method, update):
        if self.counts["frames"] < self.next_detection:
            update["detail"] = "Waiting for next grid scan"
            return
        self.next_detection = self.counts["frames"] + SEARCH_INTERVAL
        self.counts["detections"] += 1
        processed = process_grid_frame(frame, filter_method, threshold_method)
        update["times"]["Preprocess"] = sum(processed["times_ms"].values())
        update["times"]["Detect"] = processed["detection_ms"]
        grid = processed["grid"]
        if grid is None:
            update["detail"] = "Looking for a framed letter grid"
            return
        self.counts["detected"] += 1
        corners = np.float32((grid["corners"] + 0.5) * scale - 0.5)
        mask = np.zeros_like(gray)
        cv.fillConvexPoly(mask, np.int32(np.rint(corners)), 255)
        start = perf_counter()
        keypoints, descriptors = self.orb.detectAndCompute(gray, mask)
        update["times"]["Features"] = (perf_counter() - start) * 1000
        if descriptors is None or len(keypoints) < MIN_MATCHES:
            update["detail"] = "Grid found. Too few features to lock"
            return
        self.grid = {key: value for key, value in grid.items() if key not in ("rectified", "cell_map")}
        self.anchor_points = np.float32([kp.pt for kp in keypoints])
        self.anchor_desc, self.anchor_corners = descriptors, corners
        self.raw_corners = grid["corners"]
        self.frame_shape = frame.shape[:2]
        self.anchor_appearance = appearance(gray, corners, grid["rows"], grid["cols"])
        self.state = LOCK
        update["sharpness"] = self.anchor_appearance[0]
        update["detail"] = f"Grid acquired with {len(keypoints)} ORB features"

    def estimate_pose(self, gray, scale, update):
        """Fit reference-to-current pose from distinct ORB matches and distributed inliers."""
        last = (self.raw_corners + 0.5) * scale - 0.5
        x, y, w, h = cv.boundingRect(np.float32(last))
        margin = max(32, round(0.23 * max(w, h)))
        left, top = max(0, x - margin), max(0, y - margin)
        right = min(gray.shape[1], x + w + margin)
        bottom = min(gray.shape[0], y + h + margin)
        keypoints, descriptors = self.orb.detectAndCompute(gray[top:bottom, left:right], None)
        if descriptors is None or len(descriptors) < 2:
            update["why"] = "Too few ORB features"
            return None
        # Compare descriptors near their last projected position. Identical letters far
        # away should not compete with a plausible local correspondence.
        predicted = project(self.anchor_points, cv.getPerspectiveTransform(self.anchor_corners, last))
        current = np.float32([kp.pt for kp in keypoints]) + np.float32((left, top))
        radius = max(14, 0.16 * np.sqrt(cv.contourArea(last)))
        dx = predicted[:, 0, None] - current[:, 0]
        dy = predicted[:, 1, None] - current[:, 1]
        allowed = np.uint8(dx * dx + dy * dy <= radius * radius)
        # Keep the strongest reference match per current keypoint after the ratio test.
        distinct = {}
        for pair in self.matcher.knnMatch(self.anchor_desc, descriptors, k=2, mask=allowed):
            if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance and pair[0].distance < 70:
                match = pair[0]
                if match.trainIdx not in distinct or match.distance < distinct[match.trainIdx].distance:
                    distinct[match.trainIdx] = match
        matches = list(distinct.values())
        update["matches"] = len(matches)
        if len(matches) < MIN_MATCHES:
            update["why"] = "Too few distinct ORB matches"
            return None
        source = self.anchor_points[[m.queryIdx for m in matches]]
        target = current[[m.trainIdx for m in matches]]
        matrix, mask = cv.findHomography(source, target, cv.RANSAC, 2.5, maxIters=1200)
        if matrix is None or not np.isfinite(matrix).all():
            update["why"] = "Homography fit failed"
            return None
        good = mask.ravel() != 0
        count = int(good.sum())
        update["inliers"] = count
        update["inlier_ratio"] = count / len(matches)
        if count < MIN_MATCHES or count / len(matches) < 0.43:
            update["why"] = "Too few RANSAC inliers"
            return None
        hull_area = cv.contourArea(cv.convexHull(source[good]))
        coverage = hull_area / cv.contourArea(self.anchor_corners)
        update["coverage"] = coverage
        if coverage < 0.23:
            update["why"] = "Inliers cover too little of the grid"
            return None
        errors = np.linalg.norm((project(source[good], matrix) - target[good]) / scale, axis=1)
        error = float(np.median(errors))
        update["error"] = error
        if error > 2.7 or np.quantile(errors, 0.90) > 4.0:
            update["why"] = "Reprojection error is too high"
            return None
        warped = project(self.anchor_corners, matrix)
        # All four projective denominators must retain the same nonzero sign.
        depths = self.anchor_corners @ matrix[2, :2] + matrix[2, 2]
        frame_h, frame_w = gray.shape
        if (not np.isfinite(warped).all() or depths.min() * depths.max() <= 0
                or np.any(warped < (-4, -4)) or np.any(warped >= (frame_w + 4, frame_h + 4))
                or not valid_quad(warped, 26, max(900, 0.45 * cv.contourArea(last)))
                or cv.contourArea(warped) > 2.2 * cv.contourArea(last)):
            update["why"] = "Projected grid geometry is invalid"
            return None
        update["points"] = (target[good] + 0.5) / scale - 0.5
        return warped

    def update_grid(self, corners):
        size = self.grid["cell_size"]
        width, height = self.grid["cols"] * size, self.grid["rows"] * size
        forward = homography(corners, width, height)
        self.grid = {**self.grid, "corners": corners, "forward_homography": forward,
                     "inverse_homography": np.linalg.inv(forward)}

    def read_cells(self, frame, corners, visible, update):
        start = perf_counter()
        rows, cols, size = (self.grid[key] for key in ("rows", "cols", "cell_size"))
        forward = homography(corners, cols * size, rows * size)
        rect = cv.warpPerspective(frame, forward, (cols * size, rows * size))
        cells, _ = build_cell_maps(rect, np.linalg.inv(forward), rows, cols, size)
        read_grid = {**self.grid, "cell_map": cells}
        self.counts["recognitions"] += 1
        if self.first_read is None:
            self.first_read = solve_grid(read_grid, self.words, visible=visible)
            self.counts["word_search_calls"] += 4
            update["times"]["Search"] = self.first_read["search_ms"]
            sample = self.first_read["cells"]
        else:
            turn = self.first_read["orientation"] // 90
            sample = recognize_grid_cells(read_grid, (turn,), visible=visible)[0]
        update["times"]["Read"] = (perf_counter() - start) * 1000 - update["times"].get("Search", 0)
        self.votes.append(sample)
        update["detail"] = f"Accepted reading {len(self.votes)} of {self.vote_frames}"
        if len(self.votes) < self.vote_frames:
            return
        stable = vote_cells(self.votes)
        initial = self.first_read
        if np.array_equal(letters(stable), letters(initial["cells"])):
            results = initial["words"]
        else:
            start = perf_counter()
            results = search_words(stable, self.words, self.grid["neighbor_map"])
            self.counts["word_search_calls"] += 1
            update["times"]["Search"] = update["times"].get("Search", 0) + (perf_counter() - start) * 1000
        self.counts["word_updates"] += 1
        oriented = np.rot90(stable, initial["orientation"] // 90)
        self.solution = {"cells": stable, "oriented_cells": oriented, "matrix": letters(oriented),
                         "orientation": initial["orientation"], "ambiguous": initial["ambiguous"],
                         "t2_indices": initial["t2_indices"], "words": results,
                         "preview": matrix_preview(oriented)}
        self.votes.clear()
        self.first_read = None
        self.state = TRACK
        update["new"] = True
        update["detail"] = "Temporal vote complete"

    def follow(self, frame, gray, scale, update):
        self.counts["tracking_attempts"] += 1
        start = perf_counter()
        warped = self.estimate_pose(gray, scale, update) if frame.shape[:2] == self.frame_shape else None
        update["times"]["Pose"] = (perf_counter() - start) * 1000
        if warped is None:
            self.lose(update, update.get("why", "Frame resolution changed") + ". Searching again")
            return
        corners = np.float32((warped + 0.5) / scale - 0.5)
        motion = float(np.linalg.norm(corners - self.raw_corners, axis=1).mean())
        start = perf_counter()
        current = appearance(gray, warped, self.grid["rows"], self.grid["cols"])
        sharpness = current[0]
        clear = sharpness >= max(self.min_sharpness, 0.34 * self.anchor_appearance[0])
        # A repeated row can support a geometrically plausible one-cell slip.
        # Check the printed border independently of letter matches.
        sides = int(np.count_nonzero(current[3] >= 0.43 * np.maximum(0.8, self.anchor_appearance[3])))
        update.update(sharpness=sharpness, clear=clear, motion=motion, border_sides=sides)
        update["times"]["Quality"] = (perf_counter() - start) * 1000
        if sides < 3:
            self.lose(update, "Printed border disagrees with the ORB pose")
            return
        self.counts["tracked"] += 1
        self.raw_corners = corners
        previous = self.grid["corners"]
        lag = np.linalg.norm(corners - previous, axis=1).mean()
        alpha = float(np.clip(lag / 14, 0.28, 0.90))
        smoothed = np.float32(previous + alpha * (corners - previous))
        self.update_grid(smoothed if valid_quad(smoothed, 25, 900) else corners)
        if not clear:
            self.steady = 0
            update["detail"] = "Blur gate active. Reading held"
            return
        visible, changed, spread = compare_ink(self.anchor_appearance, current)
        update["times"]["Quality"] = (perf_counter() - start) * 1000
        update.update(visible=visible, changed=changed)
        if changed >= 0.27 and spread >= 3:
            self.changed_frames += 1
            self.steady = 0
            update["detail"] = f"Checking puzzle identity ({self.changed_frames}/{REPLACEMENT_FRAMES})"
            if self.changed_frames >= REPLACEMENT_FRAMES:
                self.counts["replacements"] += 1
                self.lose(update, "Puzzle changed. Previous reading cleared")
            return
        self.changed_frames = 0
        stable = motion <= max(1.7, min(5, self.grid["cell_size"] * 0.11))
        self.steady = self.steady + 1 if stable else 0
        if self.state == TRACK:
            if stable:
                self.counts["stable_frames"] += 1
            update["detail"] = "Pose updated. Stable reading reused"
        elif visible.mean() < 0.85:
            self.steady = 0
            update["detail"] = "Waiting for a clearer view of the grid"
        elif self.steady < self.lock_frames:
            update["detail"] = "Waiting for the paper to settle"
        elif self.state == LOCK:
            self.state = READ
            update["detail"] = "Pose locked. Collecting clear readings"
        else:
            self.read_cells(frame, corners, visible, update)

    def process(self, frame, filter_method="gaussian", threshold_method="adaptive"):
        self.counts["frames"] += 1
        update = {"original": frame, "times": {}, "matches": 0, "inliers": 0,
                  "new": False, "points": None, "visible": None}
        start = perf_counter()
        gray, scale = tracking_gray(frame)
        update["times"]["Gray"] = (perf_counter() - start) * 1000
        if self.state in (SEARCH, LOST):
            self.state = SEARCH
            self.acquire(frame, gray, scale, filter_method, threshold_method, update)
        else:
            self.follow(frame, gray, scale, update)
        solution = self.solution if self.changed_frames == 0 else None
        if self.grid is None:
            update.update(points=None, visible=None)
        return {**update, "state": self.state, "grid": self.grid, "solution": solution,
                "votes": len(self.votes), "vote_goal": self.vote_frames, "counts": self.counts.copy()}


def make_tracking_display(update, fps, status, debug, message):
    width, height = WINDOW_SIZE
    display = np.full((height, width, 3), NAVY, np.uint8)
    state = update["state"] if update else SEARCH
    retry = status.startswith("Retrying")
    grid = update["grid"] if update and not retry else None
    solution = update["solution"] if update and not retry else None
    frame = update["original"] if update else None
    accent = RED if retry else STATE_COLORS[state]

    def label(value, x, y, scale=0.55, color=WHITE, stroke=1, limit=1100):
        face = cv.FONT_HERSHEY_SIMPLEX
        if cv.getTextSize(value, face, scale, stroke)[0][0] > limit:
            while cv.getTextSize(value + "...", face, scale, stroke)[0][0] > limit:
                value = value[:-1]
            value += "..."
        cv.putText(display, value, (x, y), face, scale, color, stroke, cv.LINE_AA)

    def panel(x, y, w, h):
        cv.rectangle(display, (x, y), (x + w - 1, y + h - 1), PANEL, cv.FILLED)

    def image_panel(image, x, y, w, h, placeholder, source=False):
        panel(x, y, w, h)
        if image is None:
            label(placeholder, x + 16, y + h // 2, color=MUTED, limit=w - 32)
            return
        ih, iw = image.shape[:2]
        scale = min(w / iw, h / ih)
        pw, ph = max(1, round(iw * scale)), max(1, round(ih * scale))
        preview = cv.resize(image, (pw, ph), interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
        if source and grid:
            scale_xy = np.float32((pw / iw, ph / ih))
            corners = np.int32(np.rint((grid["corners"] + 0.5) * scale_xy - 0.5))
            cv.polylines(preview, [corners], True, accent, 2, cv.LINE_AA)
            for corner in corners:
                cv.circle(preview, corner, 6, NAVY, cv.FILLED, cv.LINE_AA)
                cv.circle(preview, corner, 4, accent, cv.FILLED, cv.LINE_AA)
            if debug and update["points"] is not None:
                points = np.int32(np.rint((update["points"] + 0.5) * scale_xy - 0.5))
                for point in points:
                    cv.circle(preview, point, 2, EMERALD, cv.FILLED, cv.LINE_AA)
        left, top = x + (w - pw) // 2, y + (h - ph) // 2
        display[top:top + ph, left:left + pw] = preview

    def reading_panel(x, y, w, h):
        if solution:
            panel(x, y, w, h)
            image_panel(solution["preview"], x + 8, y + 8, w - 16, h - 16, "")
        else:
            image_panel(None, x, y, w, h, "Waiting for a stable reading")

    counts = update["counts"] if update else None
    times = update["times"] if update else {}
    total_pct = 100 * counts["detections"] / counts["frames"] if counts else 0
    stable_pct = (100 * counts["stable_detections"] / counts["stable_frames"]
                  if counts and counts["stable_frames"] else None)
    resolution = f"{frame.shape[1]} x {frame.shape[0]}" if frame is not None else "--"
    fps_label = f"{fps:.1f} FPS" if fps is not None else "-- FPS"
    text = "Waiting for source" if not update else update["detail"]
    if retry:
        text = "Camera read interrupted"
    if solution:
        phase = "New reading" if update["new"] else "Cached reading"
    elif update and state in (LOCK, READ):
        phase = f'Collecting {update["votes"]}/{update["vote_goal"]}'
    else:
        phase = "No valid reading"

    label("AR Word Search Solver", 20, 36, 0.86, WHITE, 2)
    label("T4 / Tracking and robustness", 20, 62, 0.49, MUTED)
    label("DEBUG VIEW" if debug else "LIVE VIEW", 783, 35, 0.53, CYAN)
    label(f"{fps_label}  |  {resolution}", 942, 35, 0.55, CYAN, limit=218)
    label(status, 942, 61, 0.47, AMBER if retry or status == "Paused" else MUTED, limit=218)
    cv.line(display, (20, 74), (1160, 74), DIVIDER, 1)
    label(state if not retry else LOST, 20, 103, 0.62, accent, 2)
    label(f'{grid["rows"]} x {grid["cols"]} grid' if grid else "No grid pose", 149, 103, color=MUTED)
    label(phase, 330, 103, color=VIOLET if solution else MUTED)
    label(text, 595, 103, 0.49, accent, limit=565)

    if debug:
        label("Source / inlier points", 20, 132, color=CYAN)
        label("Rectified grid / canonical coordinates", 600, 132, color=CYAN)
        image_panel(frame, 20, 142, 560, 246, "Waiting for video", source=True)
        rectified = None
        if grid:
            cols, rows, cell_size = (grid[key] for key in ("cols", "rows", "cell_size"))
            rectified = cv.warpPerspective(frame, grid["forward_homography"],
                                           (cols * cell_size, rows * cell_size))
        image_panel(rectified, 600, 142, 560, 246, "No pose to rectify")
        label("Stable matrix", 20, 417, color=VIOLET)
        label("Tracking quality and uncertain cells", 600, 417, color=EMERALD)
        reading_panel(20, 427, 560, 205)
        panel(600, 427, 560, 205)
        if update and grid:
            diagnostics = []
            if "coverage" in update:
                diagnostics.append(f'Inlier hull: {100 * update["coverage"]:.0f}% of reference grid'
                                   f'  |  Border sides: {update.get("border_sides", 0)}/4')
            if "sharpness" in update:
                gate = "clear" if update.get("clear") else "waiting / blur gate"
                diagnostics.append(f'Laplacian variance: {update["sharpness"]:.1f}  ({gate})')
            if update["visible"] is not None:
                diagnostics.append(f'Aligned visible cells: {100 * update["visible"].mean():.0f}%  |  '
                                   f'Changed ink: {100 * update["changed"]:.0f}%')
            for i, value in enumerate(diagnostics):
                label(value, 616, 451 + 23 * i, 0.50, MUTED, limit=522)
            if solution:
                cells = solution["cells"]
                inspected = sorted(np.ndindex(cells.shape), key=lambda p: (
                    cells[p]["quality"] == "confident", cells[p]["margin"]))[:4]
                for i, p in enumerate(inspected):
                    cell = cells[p]
                    alternatives = "  ".join(f'{c["letter"]} {c["score"]:.2f}' for c in cell["candidates"])
                    value = f'{p}  {cell["letter"]}  {cell["quality"]}  |  '
                    value += alternatives or "No majority"
                    label(value, 616, 533 + 24 * i, 0.49, AMBER if cell["quality"] != "confident" else WHITE)
        else:
            label("No validated pose", 616, 451, color=MUTED)
    else:
        label("Source frame", 20, 132, color=CYAN)
        label("Stable matrix", 778, 132, color=VIOLET)
        image_panel(frame, 20, 142, 738, 416, "Waiting for video", source=True)
        reading_panel(778, 142, 382, 292)
        panel(20, 571, 738, 61)
        pose_note = (f'{solution["orientation"]} deg CCW' +
                     (" / uncertain" if solution["ambiguous"] else "")) if solution else "pending"
        label(f"Reading orientation  {pose_note}", 36, 597, 0.51, VIOLET)
        label("White: confident   Amber: uncertain   Red: unreadable", 36, 619, 0.46, MUTED)
        label("Target words", 778, 457, color=EMERALD)
        panel(778, 466, 382, 166)
        if solution:
            for i, (word, result) in enumerate(solution["words"].items()):
                if i == 10:
                    label(f'+{len(solution["words"]) - 10} more', 794, 624, 0.41, MUTED)
                    break
                x, y = 793 + (i % 2) * 184, 489 + (i // 2) * 28
                name, color = {EXACT_FOUND: ("Exact", EMERALD),
                               UNCERTAIN_FOUND: ("Uncertain", AMBER), NOT_FOUND: ("Missing", RED)}[result["status"]]
                label(word, x, y, 0.48, WHITE, limit=102)
                label(name, x + 105, y, 0.41, color, limit=73)
        else:
            label("Word results pending", 794, 493, color=MUTED)

    pose = f'{update["inliers"]}/{update["matches"]}' if update and "Pose" in times else "--"
    error = f'{update["error"]:.2f} px' if update and "error" in update else "--"
    stable = f"{stable_pct:.1f}%" if stable_pct is not None else "--"
    cv.line(display, (20, 644), (1160, 644), DIVIDER, 1)
    label(f"Inliers / matches  {pose}   |   Reprojection  {error}", 20, 667, 0.50, EMERALD if grid else MUTED)
    label(f"Full detection  {total_pct:.1f}% overall  /  {stable} stable", 756, 667, 0.48, CYAN, limit=404)
    durations = "    ".join(f"{task} {times[task]:.2f} ms" if task in times else f"{task} skipped"
                            for task in ("Gray", "Preprocess", "Detect", "Features", "Pose", "Quality", "Read", "Search"))
    label(durations, 20, 690, 0.44, CYAN, limit=1140)
    if message:
        label(message, 20, 711, 0.42, RED if "failed" in message else MUTED, limit=1140)
    cv.line(display, (20, 718), (1160, 718), DIVIDER, 1)
    label("Q  Quit     P  Pause / Resume     S  Save Original     D  Toggle Debug", 20, 742, 0.51, MUTED)
    return display


def synthetic_frame(board, size=420, rotation=0, tilt=0, offset=(0, 0), *,
                    blur=0, shade=False, occlude=False):
    """Generate a 720p frame and known corners with a pinhole camera model."""
    h, w = board.shape[:2]
    x, y = np.float32((w, h)) / max(w, h) * (size / 2)
    points = np.array(((-x, -y), (x, -y), (x, y), (-x, y)))
    angle = np.deg2rad(tilt)
    focal = 780
    xy = points * (np.cos(angle), 1) * (focal / (focal - points[:, :1] * np.sin(angle)))
    angle = np.deg2rad(rotation)
    c, s = np.cos(angle), np.sin(angle)
    corners = np.float32(xy @ ((c, s), (-s, c)) + (640 + offset[0], 360 + offset[1]))
    if occlude:
        board = board.copy()
        board[:h // 2, :w // 2] = (139, 156, 197)
    inverse = np.linalg.inv(homography(corners, w, h))
    frame = cv.warpPerspective(board, inverse, (1280, 720), borderValue=(217, 217, 217))
    if shade:
        gradient = np.linspace(0.45, 1, 1280, dtype=np.float32)
        frame = np.uint8(frame * gradient[None, :, None])
    if blur:
        frame = cv.blur(frame, (blur, 1))
    return frame, corners


def write_performance_clip(board, video):
    """Write the 84-frame T4 benchmark with no changes to motion or encoding."""
    writer = cv.VideoWriter(str(video), cv.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    if not writer.isOpened():
        raise OSError("Could not open the MJPG experiment video writer.")
    frame_count, stable_start = 84, 12
    try:
        for i in range(frame_count):
            frame, _ = synthetic_frame(board, offset=(round(2 * np.sin(i / 5)), (i // 8) % 2))
            writer.write(frame)
    finally:
        writer.release()
    return frame_count, stable_start


def performance_experiment(board, words, settings, work, show):
    from .T3_Recognition_Search import make_recognition_display, process_frame

    video = work / "stable_720p.avi"
    frame_count, stable_start = write_performance_clip(board, video)
    report = {"frames": frame_count, "resolution": [1280, 720], "source_fps": 30,
              "stable_interval_1_based": [stable_start + 1, frame_count],
              "timing": "HighGUI display, decode, processing, rendering and event wait" if show else
              "Offscreen render, decode and processing. No display or file playback pacing"}
    tracker = GridTracker(words, **settings)
    report["mode"] = "display" if show else "offscreen"
    for name, process, render in (
        ("T3", partial(process_frame, words=words, confidence=MIN_CONFIDENCE, margin=MIN_MARGIN),
         make_recognition_display),
        ("T4", tracker.process, make_tracking_display),
    ):
        intervals, active, stages = [], [], []
        previous_grid = False

        def record(processed, fps):
            nonlocal previous_grid
            grid = processed["grid"] is not None
            if name == "T3":
                solution = processed["solution"]
                times = {"Detect": processed["detection_ms"],
                         "Preprocess": sum(processed["times_ms"].values())}
                if solution:
                    times.update(Read=solution["recognition_ms"], Search=solution["search_ms"])
            else:
                times = processed["times"]
            stages.append(times)
            if fps is not None:
                intervals.append(fps)
                if len(stages) > stable_start and grid and previous_grid:
                    active.append(fps)
            previous_grid = grid

        if show:
            run_live(video, "gaussian", "adaptive", work, process=process, render=render,
                     window_title=f"720p performance comparison | {name}", window_size=WINDOW_SIZE,
                     on_frame=record)
        else:
            from .T1_Video_Preprocessing import VideoSource

            source = VideoSource(video)
            previous = None
            try:
                while True:
                    start = perf_counter()
                    frame = source.read()
                    if frame is None:
                        break
                    processed = process(frame, "gaussian", "adaptive")
                    fps = None if previous is None else 1 / (start - previous)
                    render(processed, fps, "Playing video", False, "")
                    record(processed, fps)
                    previous = start
            finally:
                source.release()
        if len(stages) != frame_count:
            raise OSError(f"{name} benchmark expected {frame_count} frames, received {len(stages)}.")

        def stage_median(key):
            samples = [times[key] for times in stages if key in times]
            return round(median(samples), 3) if samples else None

        stable = stages[stable_start:]
        detected = sum("Detect" in times for times in stages)
        counts = tracker.counts.copy() if name == "T4" else {
            "frames": frame_count, "detections": detected,
            "detected": sum("Read" in times for times in stages),
            "tracking_attempts": 0, "tracked": 0, "recognitions": sum("Read" in times for times in stages),
            "word_search_calls": 4 * sum("Search" in times for times in stages),
            "word_updates": sum("Search" in times for times in stages),
        }
        report[name] = {"counts": counts, "session_median_fps": round(median(intervals), 2),
                        "stable_grid_median_fps": round(median(active), 2) if active else None,
                        "stable_grid_intervals": len(active),
                        "detection_percent_overall": round(100 * detected / frame_count, 2),
                        "detection_percent_stable_interval": round(
                            100 * sum("Detect" in times for times in stable) / len(stable), 2),
                        "median_ms_when_run": {key: stage_median(key) for key in (
                            "Pose", "Detect", "Preprocess", "Quality", "Read", "Search")}}
        print(name, report[name], flush=True)
    return report


def recognition_check(update, truth, words):
    solution = update["solution"]
    if solution is None:
        return {"passed": False, "accuracy": None, "correct_exact_word_set": False}
    expected = np.array([list(row) for row in truth])
    cells = np.array([[{"letter": value, "quality": "confident"} for value in row] for row in expected])
    expected_words = {word for word, result in search_words(cells, words, max_substitutions=0).items()
                      if result["status"] == EXACT_FOUND}
    actual_words = {word for word, result in solution["words"].items() if result["status"] == EXACT_FOUND}
    # A 180-degree ambiguity can be genuine when only symmetric letters or few words are present.
    actual = solution["matrix"]
    accuracy = max((float((np.rot90(actual, k) == expected).mean()) for k in range(4)
                    if np.rot90(actual, k).shape == expected.shape), default=0.0)
    return {"passed": accuracy >= 0.95 and expected_words == actual_words,
            "accuracy": round(accuracy, 4), "correct_exact_word_set": expected_words == actual_words,
            "exact_words": sorted(actual_words)}


def robustness_experiment(board, truth, rectangular, rectangular_truth, words, settings):
    def run(tracker, sequence, canonical=False):
        frames, last = [], None
        for frame, expected_pose in sequence:
            last = tracker.process(frame)
            grid = last["grid"]
            error = None
            if grid and expected_pose is not None:
                actual = grid["corners"]
                turns = (0,) if canonical else range(4)
                error = min(float(np.sqrt(np.mean(np.sum((actual - np.roll(expected_pose, k, axis=0)) ** 2,
                                                          axis=1)))) for k in turns)
            frames.append({"state": last["state"], "error": error, "inliers": last["inliers"],
                           "matches": last["matches"], "clear": last.get("clear"),
                           "sharpness": last.get("sharpness"), "read": "Read" in last["times"],
                           "published": last["solution"] is not None, "changed": last.get("changed"),
                           "detail": last["detail"]})
        return frames, last

    def repeated(image, count=10, **options):
        fixture = synthetic_frame(image, **options)
        return [fixture] * count

    def measure_motion(image, expected, sequence):
        tracker = GridTracker(words, **settings)
        run(tracker, repeated(image))
        frames, last = run(tracker, sequence, canonical=True)
        errors = [row["error"] for row in frames if row["error"] is not None]
        valid = sum(row["state"] == TRACK and row["error"] is not None and row["error"] <= 10
                    for row in frames)
        return {"pose_passed": valid == len(frames),
                "passed": valid == len(frames) and recognition_check(last, expected, words)["passed"],
                "frames": len(frames), "tracking_within_10_px": valid,
                "max_corner_rms_px": round(max(errors), 2) if errors else None,
                "min_inliers": min(row["inliers"] for row in frames), "losses": tracker.counts["losses"],
                "new_reads": sum(row["read"] for row in frames),
                "final_reading": recognition_check(last, expected, words)}

    report = {"maximum_corner_rms_for_success_px": 10,
              "recognition_criterion": "At least 95% correct letters after aligning quarter-turns, "
              "and the exact set of target words from the labelled grid"}
    report["translation_rotation"] = measure_motion(board, truth, [
        synthetic_frame(board, rotation=angle, offset=(round(55 * np.sin(np.deg2rad(angle))),
                                                       round(24 * np.sin(np.deg2rad(angle * 2)))))
        for angle in range(0, 361, 5)])
    report["distance_perspective"] = measure_motion(board, truth, [
        synthetic_frame(board, size=420 - 5 * i, tilt=i * 2) for i in range(21)])
    report["rectangular_rotation"] = {"shape": [len(rectangular_truth), len(rectangular_truth[0])],
                                       **measure_motion(rectangular, rectangular_truth, [
        synthetic_frame(rectangular, rotation=angle) for angle in range(0, 97, 4)])}
    report["quarter_occlusion"] = measure_motion(board, truth, repeated(board, 8, occlude=True))
    report["uneven_lighting"] = measure_motion(board, truth, repeated(board, 8, shade=True))

    tracker = GridTracker(words, **settings)
    fixture = repeated(board, 1)[0]
    ramp = [fixture] + [synthetic_frame(board, blur=length) for length in (7, 9, 13)]
    blur, _ = run(tracker, [*ramp, *repeated(board, 3, blur=13)])
    recovered, last = run(tracker, repeated(board, 12))
    report["motion_blur"] = {
        "kernel_px": [7, 9, 13], "blurred_frames": len(blur) - 1,
        "rejected_by_blur_gate": sum(row["clear"] is False for row in blur[1:]),
        "without_valid_pose": sum(row["state"] in (LOST, SEARCH) for row in blur[1:]),
        "recognitions_during_blur": sum(row["read"] for row in blur[1:]),
        "recovered": recognition_check(last, truth, words),
        "frames_until_track_again": next((i + 1 for i, row in enumerate(recovered) if row["state"] == TRACK), None),
    }
    blank = np.full((720, 1280, 3), 217, np.uint8)
    lost, _ = run(tracker, [(blank, None)] * 8)
    recovered, last = run(tracker, repeated(board, 12, offset=(65, -20)))
    report["disappearance"] = {"states": [row["state"] for row in lost],
                               "stale_solution_frames": sum(row["published"] for row in lost),
                               "recovered": recognition_check(last, truth, words),
                               "frames_until_track_again": next((i + 1 for i, row in enumerate(recovered)
                                                                 if row["state"] == TRACK), None)}

    # The second board keeps the original border and dimensions but changes distributed letters.
    # Retain the rest of the same glyphs to challenge both ORB and the identity check.
    rows, cols = len(truth), len(truth[0])
    step = board.shape[0] // rows
    inset = max(5, step // 10)

    def replace_cells(destination, source):
        changed_board = board.copy()
        changed_truth = np.array([list(row) for row in truth])
        for dest, src in zip(destination, source):
            r, c = divmod(int(dest), cols)
            sr, sc = divmod(int(src), cols)
            changed_board[r*step+inset:(r+1)*step-inset, c*step+inset:(c+1)*step-inset] = (
                board[sr*step+inset:(sr+1)*step-inset, sc*step+inset:(sc+1)*step-inset])
            changed_truth[r, c] = truth[sr][sc]
        return changed_board, changed_truth

    report["same_size_replacement"] = []
    for fraction in (0.65, 0.85):
        trial = GridTracker(words, **settings)
        run(trial, repeated(board))
        indices = np.random.default_rng(17).permutation(rows * cols)[:round(rows * cols * fraction)]
        shuffled, replacement_truth = replace_cells(indices, np.roll(indices, 1))
        alternate, last = run(trial, repeated(shuffled, 18))
        first_loss = next((i for i, row in enumerate(alternate) if row["state"] == LOST), len(alternate))
        report["same_size_replacement"].append({
            "shape": [rows, cols],
            "changed_cells": int((replacement_truth != np.array([list(r) for r in truth])).sum()),
            "identity_confirmations": trial.counts["replacements"],
            "events": [row["detail"] for row in alternate if row["state"] == LOST or "identity" in row["detail"]],
            "stale_solution_before_first_loss": sum(row["published"] for row in alternate[:first_loss]),
            "new_reading": recognition_check(last, replacement_truth, words),
        })

    indices = np.arange(rows * cols)
    repetitive, _ = replace_cells(indices, np.full_like(indices, cols * 2 + 2))
    report["repeated_letter_orb"] = []
    for name, image in (("original", board), ("same_glyph_in_every_cell", repetitive)):
        trial = GridTracker(words, **settings)
        run(trial, repeated(image))
        frames, _ = run(trial, [synthetic_frame(image, offset=(x, 0)) for x in (0, 10, 21, 42, 84)],
                        canonical=True)
        report["repeated_letter_orb"].append({"board": name, "offset_px": [0, 10, 21, 42, 84],
                                              "state": [row["state"] for row in frames],
                                              "matches": [row["matches"] for row in frames],
                                              "inliers": [row["inliers"] for row in frames],
                                              "corner_rms_px": [round(row["error"], 2) if row["error"] is not None
                                                                else None for row in frames]})

    report["cell_size_sweep"] = []
    for size in (400, 340, 280, 240, 210, 180, 150, 120, 100):
        trial = GridTracker(words, **settings)
        sequence = repeated(board, 10, size=size)
        _, last = run(trial, sequence)
        cell_pixels = min(size / rows, size / cols)
        report["cell_size_sweep"].append({"cell_pixels": cell_pixels, "state": last["state"],
                                          **recognition_check(last, truth, words)})
    report["tilt_sweep"] = []
    for angle in (0, 15, 25, 35, 45, 50, 55, 60, 65, 70):
        trial = GridTracker(words, **settings)
        frames, last = run(trial, repeated(board, 10, tilt=angle))
        report["tilt_sweep"].append({"angle_deg": angle, "state": last["state"],
                                     "final_corner_rms_px": frames[-1]["error"],
                                     **recognition_check(last, truth, words)})
    report["smallest_passing_cell_pixels"] = min((row["cell_pixels"] for row in report["cell_size_sweep"]
                                                  if row["passed"]), default=None)
    report["largest_passing_tilt_deg"] = max((row["angle_deg"] for row in report["tilt_sweep"]
                                              if row["passed"] and row["final_corner_rms_px"] is not None
                                              and row["final_corner_rms_px"] <= 10), default=None)
    return report


def run_experiments(words, settings, output, show):
    print(f"Python {sys.version.split()[0]}, OpenCV {cv.__version__}, NumPy {np.__version__}", flush=True)
    truth = json.loads((ROOT / "T3_ground_truth.json").read_text(encoding="utf-8"))
    paths = "Examples/example_1.png", "Examples/example_2.jpg"
    boards = []
    for path in paths:
        frame = read_image(ROOT / path)
        grid = process_grid_frame(frame)["grid"]
        if grid is None:
            raise ValueError(f"T2 could not extract the experiment fixture: {path}")
        boards.append(grid["rectified"])
    with TemporaryDirectory(prefix="wordsearch-t4-") as folder:
        performance = performance_experiment(boards[0], words, settings, Path(folder), show)
    second_truth = truth[paths[1]]
    row_height = boards[1].shape[0] // len(second_truth)
    # Remove two rows and preserve the printed bottom border to exercise an 10-by-12 grid.
    rectangular = boards[1][:-2 * row_height].copy()
    border = max(3, row_height // 12)
    rectangular[-border:] = boards[1][-border:]
    robustness = robustness_experiment(boards[0], truth[paths[0]], rectangular, second_truth[:-2], words, settings)
    output.write_text(json.dumps({"python": sys.version.split()[0], "numpy": np.__version__,
                                  "opencv": cv.__version__, "opencv_python": version("opencv-python"),
                                  "opencv_threads": cv.getNumThreads(), "settings": settings,
                                  "performance": performance, "synthetic_robustness": robustness},
                                 indent=2) + "\n", encoding="utf-8")
    print(f"Evaluation saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", help="Camera index, video file or sequential image directory (default: 0)")
    mode.add_argument("--experiments", action="store_true", help="Measure T3 and T4 on the same 720p clip")
    parser.add_argument("--offscreen", action="store_true", help="Benchmark rendering without HighGUI or playback pacing")
    parser.add_argument("--words", type=Path, default=ROOT / "Examples" / "words.txt")
    parser.add_argument("--snapshots", type=Path, default=ROOT / "snapshots")
    parser.add_argument("--output", type=Path, default=ROOT / "T4_evaluation.json")
    parser.add_argument("--lock-frames", type=int, default=2, help="Consecutive steady, clear frames")
    parser.add_argument("--vote-frames", type=int, default=3, help="Number of clear readings to vote on")
    parser.add_argument("--min-sharpness", type=float, default=35.0, help="Minimum aligned Laplacian variance")
    args = parser.parse_args()
    if args.lock_frames < 1 or args.vote_frames < 3 or not np.isfinite(args.min_sharpness) or args.min_sharpness < 0:
        parser.error("Require positive --lock-frames, --vote-frames >= 3, and finite --min-sharpness >= 0")
    if args.offscreen and not args.experiments:
        parser.error("--offscreen requires --experiments")
    settings = {key: getattr(args, key) for key in ("lock_frames", "vote_frames", "min_sharpness")}
    try:
        words = load_words(args.words)
        template_bank()
        if args.experiments:
            run_experiments(words, settings, args.output, show=not args.offscreen)
        else:
            source = args.source if args.source is not None else "0"
            source = int(source) if source.isascii() and source.isdecimal() else Path(source)
            tracker = GridTracker(words, **settings)
            run_live(source, "gaussian", "adaptive", args.snapshots, process=tracker.process,
                     render=make_tracking_display, window_title=WINDOW_TITLE, window_size=WINDOW_SIZE)
            if tracker.counts["frames"]:
                ratio = 100 * tracker.counts["detections"] / tracker.counts["frames"]
                print(f"Full detection: {ratio:.2f}% of processed frames. {tracker.counts}")
    except (OSError, ValueError, cv.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

