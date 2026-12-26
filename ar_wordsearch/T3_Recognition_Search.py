"""T3: classical letter recognition, orientation selection, and word search."""

import argparse
import json
import string
import sys
from collections import Counter, defaultdict
from functools import lru_cache, partial
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from .T1_Video_Preprocessing import (
    FILTERS, ROOT, THRESHOLDS, TITLE, filter_image, noise_and_blur_cases, read_image,
    run_live, threshold_image, timed_call, uneven_lighting,
)
from .T2_Grid_Detection import (
    AMBER, CYAN, DIVIDER, EMERALD, MUTED, NAVY, PANEL, RED, VIOLET, WHITE,
    draw_frame_outline, process_grid_frame,
)


ALPHABET = string.ascii_uppercase
FONTS = (cv.FONT_HERSHEY_SIMPLEX, cv.FONT_HERSHEY_DUPLEX, cv.FONT_HERSHEY_COMPLEX,
         cv.FONT_HERSHEY_TRIPLEX, cv.FONT_HERSHEY_PLAIN)
CANVAS = 24
INK_SIZE = 20
MIN_CONFIDENCE = 0.63
MIN_MARGIN = 0.075
EXACT_FOUND = "EXACT_FOUND"
UNCERTAIN_FOUND = "UNCERTAIN_FOUND"
NOT_FOUND = "NOT_FOUND"
DIRECTIONS = tuple((dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
WINDOW_TITLE = f"{TITLE} | T3 Recognition and Search"
WINDOW_SIZE = (1180, 760)


def extract_glyph(cell, filter_method=None, threshold_method="otsu"):
    """Isolate a central ink component and fit it onto a square canvas."""
    gray = cv.cvtColor(cell, cv.COLOR_BGR2GRAY) if cell.ndim == 3 else cell
    h, w = gray.shape
    dy, dx = max(1, round(h * 0.12)), max(1, round(w * 0.12))
    gray = gray[dy:h-dy, dx:w-dx]
    if min(gray.shape) < 6:
        return None
    if filter_method is not None:
        gray = filter_image(gray, filter_method)
    low, high, _, _ = cv.minMaxLoc(gray)
    if high - low < 23:
        return None
    mask = threshold_image(gray, threshold_method)

    h, w = mask.shape
    _, labels, stats, centers = cv.connectedComponentsWithStats(mask, connectivity=8)
    left, top, widths, heights, areas = stats[1:].T
    # Frame fragments tend to touch a crop edge and occupy a long, thin strip.
    border = ((left == 0) | (top == 0) | (left + widths == w) | (top + heights == h))
    strip = border & ((widths > 0.85 * w) | (heights > 0.85 * h))
    valid = ((areas >= max(4, gray.size * 0.010)) & (areas < gray.size * 0.69)
             & (np.maximum(widths / w, heights / h) >= 0.22) & ~strip)
    if not valid.any():
        return None
    distance = np.sum((centers[1:] / (w, h) - 0.5) ** 2, axis=1)
    rank = np.where(valid, areas / (1 + 12 * distance), 0)
    label = int(rank.argmax()) + 1
    x, y, glyph_w, glyph_h, _ = stats[label]
    glyph = (labels[y:y+glyph_h, x:x+glyph_w] == label).astype(np.uint8) * 255
    scale = INK_SIZE / max(glyph_w, glyph_h)
    width, height = max(1, round(glyph_w * scale)), max(1, round(glyph_h * scale))
    glyph = cv.resize(glyph, (width, height),
                      interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
    if glyph.max() < 110:
        return None
    canvas = np.zeros((CANVAS, CANVAS), np.uint8)
    x, y = (CANVAS - width) // 2, (CANVAS - height) // 2
    canvas[y:y+height, x:x+width] = glyph
    return canvas, glyph_w / glyph_h


def hole_count(binary):
    contours, hierarchy = cv.findContours(binary, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    return (sum(hierarchy[0, i, 3] >= 0 and cv.contourArea(c) >= 2
                for i, c in enumerate(contours)) if hierarchy is not None else 0)


def glyph_features(images, aspects, holes=None):
    """Measure holes, aspect, base width, and inclination through the center."""
    binary = (np.asarray(images) >= 110).astype(np.uint8)
    if holes is None:
        holes = [hole_count(image) for image in binary]
    points = np.arange(CANVAS, dtype=np.int16)[None, :]
    occupied_rows = binary.any(axis=2)
    occupied_cols = binary.any(axis=1)
    top = np.where(occupied_rows, points, CANVAS).min(axis=1, keepdims=True)
    bottom = np.where(occupied_rows, points, 0).max(axis=1, keepdims=True)
    left = np.where(occupied_cols, points, CANVAS).min(axis=1, keepdims=True)
    right = np.where(occupied_cols, points, 0).max(axis=1, keepdims=True)
    width = np.maximum(1, right - left + 1)
    lower_rows = points >= top + (bottom - top) * 0.71
    lower = (binary & lower_rows[:, :, None]).any(axis=1)
    base = (np.where(lower, points, 0).max(axis=1)
            - np.where(lower, points, CANVAS).min(axis=1) + 1) / width.ravel()
    core = np.abs(points - (left + right) / 2) <= width * 0.24
    counts = binary.sum(axis=1) * core
    y_sum = (binary * points[:, :, None]).sum(axis=1) * core
    mass = np.maximum(1, counts.sum(axis=1))
    # Covariance in the central band distinguishes a diagonal N from a crossbar H.
    mx = (counts * points).sum(axis=1) / mass
    my = y_sum.sum(axis=1) / mass
    covariance = (y_sum * points).sum(axis=1) / mass - mx * my
    variance = (counts * points ** 2).sum(axis=1) / mass - mx ** 2
    slope = np.clip(covariance / np.maximum(variance, 1), -1.5, 1.5)
    return np.float32(np.column_stack((holes, np.log(aspects), base, slope)))


def normalized_vectors(images):
    """Zero-mean unit vectors turn a dot product into NCC for aligned patches."""
    vectors = np.asarray(images, np.float32).reshape(-1, CANVAS * CANVAS)
    vectors -= vectors.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-6)


@lru_cache(maxsize=1)
def template_bank():
    images, aspects = [], []
    for letter in ALPHABET:
        for font in FONTS:
            for stroke in (2, 4, 6):
                image = np.full((104, 104), 255, np.uint8)
                scale = 2.7 if font == cv.FONT_HERSHEY_PLAIN else 1.65
                base = "O" if letter == "Q" and stroke == 6 else letter
                (w, h), _ = cv.getTextSize(base, font, scale, stroke)
                x, y = (104-w)//2, (104+h)//2
                cv.putText(image, base, (x, y), font, scale, 0, stroke, cv.LINE_AA)
                if letter == "Q" and stroke == 6:
                    # Several printed fonts use a short tail partly inside the bowl.
                    cv.line(image, (52 + w//8, y-h//4), (52+w//4, y+5), 0, 5, cv.LINE_AA)
                if letter == "I" and stroke == 6:
                    # Add a second common capital I design with top and bottom serifs.
                    image.fill(255)
                    span = round(h * 0.30)
                    cv.line(image, (52, y-h), (52, y), 0, 8, cv.LINE_AA)
                    for bar in (y-h, y):
                        cv.line(image, (52-span, bar), (52+span, bar), 0, 5, cv.LINE_AA)
                glyph, aspect = extract_glyph(image)
                images.append(glyph)
                aspects.append(aspect)
    return normalized_vectors(images), glyph_features(images, aspects)


def match_glyphs(glyphs, *, use_features=True, confidence=MIN_CONFIDENCE, margin=MIN_MARGIN,
                 holes=None):
    """Return one recognition dictionary per glyph; templates are grouped by letter."""
    results = [{"letter": "?", "score": 0.0, "margin": 0.0, "quality": "unknown",
                "candidates": [], "normalized": None} for _ in glyphs]
    present = [i for i, glyph in enumerate(glyphs) if glyph is not None]
    if not present:
        return results
    images = [glyphs[i][0] for i in present]
    templates, template_features = template_bank()
    scores = normalized_vectors(images) @ templates.T
    np.clip(scores, -1, 1, out=scores)
    reranked = scores
    if use_features:
        known_holes = [holes[i] for i in present] if holes is not None else None
        features = glyph_features(images, [glyphs[i][1] for i in present], known_holes)
        penalty = np.zeros_like(scores)
        for index, (weight, cap) in enumerate(((0.105, 0.105), (0.13, 0.11),
                                                (0.075, 0.075), (0.19, 0.16))):
            delta = np.abs(features[:, index, None] - template_features[None, :, index])
            penalty += np.minimum(weight * delta, cap)
        reranked = scores - penalty

    by_letter = reranked.reshape(len(present), len(ALPHABET), -1)
    templates_per_letter = by_letter.shape[2]
    best_template = by_letter.argmax(axis=2)
    by_letter = by_letter.max(axis=2)
    rankings = np.argsort(-by_letter, axis=1, kind="stable")[:, :3]
    for row, index in enumerate(present):
        candidates = []
        for letter in rankings[row]:
            score = float(by_letter[row, letter])
            template = int(letter) * templates_per_letter + best_template[row, letter]
            candidates.append({"letter": ALPHABET[letter], "score": score,
                               "ncc": float(scores[row, template])})
        best, second = candidates[:2]
        gap = best["score"] - second["score"]
        quality = ("unknown" if best["score"] < 0.30 else
                   "confident" if best["score"] >= confidence and gap >= margin else "uncertain")
        results[index] = {
            "letter": "?" if quality == "unknown" else best["letter"],
            "score": best["score"], "margin": gap, "quality": quality,
            "candidates": candidates, "normalized": images[row],
        }
    return results


def load_words(path):
    words = dict.fromkeys(line.strip().upper() for line in path.read_text(
        encoding="utf-8-sig").splitlines() if line.strip())
    if not words or any(set(word) - set(ALPHABET) for word in words):
        raise ValueError("The word file must contain one English A-Z word per nonempty line.")
    return tuple(words)


def replacement(cell, expected):
    if cell["quality"] != "uncertain":
        return None
    for candidate in cell["candidates"]:
        gap = cell["score"] - candidate["score"]
        if candidate["letter"] == expected and candidate["score"] >= 0.52 and gap <= 0.09:
            return {"from": cell["letter"], "to": expected, "score": candidate["score"],
                    "original_score": cell["score"], "score_difference": gap}
    return None


def find_occurrences(cells, word, neighbor_map, substitutions_allowed, starts, alternatives):
    rows, cols = cells.shape
    occurrences, seen = [], set()
    eligible_starts = starts.get(word[0], [])
    if substitutions_allowed:
        eligible_starts = [*eligible_starts, *alternatives.get(word[0], {})]
    for start in eligible_starts:
        row, col = start
        if len(word) == 1:
            directions = ((0, 0),)
        elif neighbor_map is None:
            directions = DIRECTIONS
        else:
            directions = ((y-row, x-col) for y, x in neighbor_map[start])
        for dy, dx in directions:
            end = (row + (len(word)-1)*dy, col + (len(word)-1)*dx)
            if not (0 <= end[0] < rows and 0 <= end[1] < cols):
                continue
            changes = []
            for i, expected in enumerate(word):
                position = (row+i*dy, col+i*dx)
                if cells[position]["letter"] == expected:
                    continue
                change = (alternatives.get(expected, {}).get(position)
                          if len(changes) < substitutions_allowed else None)
                if change is None:
                    break
                changes.append({"cell": position, **change})
            else:
                # Require stronger evidence when two letters need replacement.
                if len(changes) == 2 and any(c["score"] < 0.60 or c["score_difference"] > 0.06
                                             for c in changes):
                    continue
                path = tuple((row+i*dy, col+i*dx) for i in range(len(word)))
                key = min(path, path[::-1]) if word == word[::-1] else path
                if key not in seen:
                    seen.add(key)
                    occurrences.append({"start": start, "end": end, "direction": (dy, dx),
                                        "cells": path, "substitutions": changes})
    return occurrences


def search_words(cells, words, neighbor_map=None, max_substitutions=2):
    """Search an array of cell recognition dictionaries indexed in T2 coordinates."""
    if not 0 <= max_substitutions <= 2:
        raise ValueError("Allow zero, one, or two substitutions.")
    starts = defaultdict(list)
    alternatives = defaultdict(dict)
    for position, cell in np.ndenumerate(cells):
        starts[cell["letter"]].append(position)
        if max_substitutions and cell["quality"] == "uncertain":
            for candidate in cell["candidates"]:
                letter = candidate["letter"]
                if letter != cell["letter"]:
                    change = replacement(cell, letter)
                    if change is not None:
                        alternatives[letter][position] = change
    results = {}
    for word in dict.fromkeys(words):
        exact = find_occurrences(cells, word, neighbor_map, 0, starts, alternatives)
        tolerant = (find_occurrences(cells, word, neighbor_map, max_substitutions,
                                     starts, alternatives)
                    if not exact and max_substitutions else [])
        status = EXACT_FOUND if exact else UNCERTAIN_FOUND if tolerant else NOT_FOUND
        results[word] = {"word": word, "status": status, "exact": exact, "tolerant": tolerant}
    return results


def recognize_grid_cells(grid, orientations, *, confidence=MIN_CONFIDENCE, margin=MIN_MARGIN,
                         use_features=True, visible=None):
    """Return one matrix in T2 cell order per requested quarter-turn."""
    shape = grid["rows"], grid["cols"]
    extracted = [extract_glyph(grid["cell_map"][index]["image"])
                 if visible is None or visible[index] else None for index in np.ndindex(shape)]
    empty = np.zeros((CANVAS, CANVAS), np.uint8)
    patches = np.array([glyph[0] if glyph is not None else empty for glyph in extracted])
    rotations = [
        (patch, 1/glyph[1] if k % 2 else glyph[1]) if glyph is not None else None
        for k in orientations for patch, glyph in zip(np.rot90(patches, k, axes=(1, 2)), extracted)
    ]
    # Enclosed holes are unchanged by a quarter-turn.
    holes = [hole_count((patch >= 110).astype(np.uint8)) if glyph is not None else 0
             for patch, glyph in zip(patches, extracted)] * len(orientations) if use_features else None
    recognized = match_glyphs(rotations, use_features=use_features,
                              confidence=confidence, margin=margin, holes=holes)
    return np.asarray(recognized, dtype=object).reshape(len(orientations), *shape)


def solve_grid(grid, words, *, confidence=MIN_CONFIDENCE, margin=MIN_MARGIN,
               max_substitutions=2, use_features=True, visible=None):
    """Read all four CCW orientations and keep word paths in original T2 indices."""
    start = perf_counter()
    shape = grid["rows"], grid["cols"]
    positions = np.arange(np.prod(shape)).reshape(shape)
    recognized = recognize_grid_cells(grid, range(4), confidence=confidence, margin=margin,
                                      use_features=use_features, visible=visible)
    recognition_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    readings = []
    for k, cells in enumerate(recognized):
        results = search_words(cells, words, grid["neighbor_map"], max_substitutions)
        statuses = [result["status"] for result in results.values()]
        evidence = (statuses.count(EXACT_FOUND), statuses.count(UNCERTAIN_FOUND),
                    float(np.mean([cell["score"] for cell in cells.flat])))
        readings.append((evidence, k, cells, results))
    readings.sort(key=lambda reading: reading[0], reverse=True)
    evidence, k, cells, results = readings[0]
    if evidence[:2] == (0, 0):
        evidence, k, cells, results = next(reading for reading in readings if reading[1] == 0)
        ambiguous = True
    else:
        second = readings[1][0]
        ambiguous = evidence[0] == 0 or (evidence[:2] == second[:2]
                                          and evidence[2] - second[2] < 0.025)
    source_indices = np.rot90(positions, k)
    index_map = np.stack(np.unravel_index(source_indices, shape), axis=-1)
    oriented = np.rot90(cells, k)
    return {
        "orientation": k * 90, "ambiguous": ambiguous, "cells": cells,
        "oriented_cells": oriented, "t2_indices": index_map, "words": results,
        "matrix": np.array([[cell["letter"] for cell in row] for row in oriented]),
        "recognition_ms": recognition_ms, "search_ms": (perf_counter() - start) * 1000,
        "orientation_evidence": {heading * 90: scores for scores, heading, _, _ in readings},
    }


def process_frame(original, filter_method, threshold_method, *, words, confidence, margin):
    processed = process_grid_frame(original, filter_method, threshold_method)
    grid = processed["grid"]
    processed["solution"] = (solve_grid(grid, words, confidence=confidence, margin=margin)
                             if grid is not None else None)
    return processed


def independent_samples():
    """Render A-Z in four styles outside the template bank at varying sizes."""
    fonts = (cv.FONT_HERSHEY_COMPLEX_SMALL, cv.FONT_HERSHEY_SCRIPT_SIMPLEX,
             cv.FONT_HERSHEY_COMPLEX | cv.FONT_ITALIC, cv.FONT_HERSHEY_SCRIPT_COMPLEX)
    step = 48
    labels = np.array(list(ALPHABET) * len(fonts)).reshape(8, 13)
    image = np.full((8 * step, 13 * step), 238, np.uint8)
    rng = np.random.default_rng(535)
    for (row, col), letter in np.ndenumerate(labels):
        font = fonts[row // 2]
        scale = rng.uniform(0.65, 1.18)
        stroke = int(rng.integers(1, 4))
        (w, h), _ = cv.getTextSize(letter, font, scale, stroke)
        x = col * step + (step - w) // 2
        y = row * step + (step + h) // 2
        cv.putText(image, letter, (x, y), font, scale, 22, stroke, cv.LINE_AA)
    image = cv.GaussianBlur(image, (3, 3), 0.75)
    image = np.clip(image + rng.normal(0, 5, image.shape), 0, 255).astype(np.uint8)
    return labels, image


def read_fixed_cells(gray, shape, filter_method=None, threshold_method="otsu", *,
                     use_features=True, confidence=MIN_CONFIDENCE, margin=MIN_MARGIN):
    rows, cols = shape
    step = gray.shape[0] // rows
    assert gray.shape == (rows * step, cols * step)
    glyphs = [extract_glyph(gray[y*step:(y+1)*step, x*step:(x+1)*step],
                            filter_method, threshold_method) for y, x in np.ndindex(shape)]
    return match_glyphs(glyphs, use_features=use_features, confidence=confidence, margin=margin)


def accuracy_counts(truth, predicted):
    return {
        "samples": len(predicted),
        "correct": sum(expected == cell["letter"] for expected, cell in zip(truth, predicted)),
        "top3_correct": sum(any(c["letter"] == expected for c in cell["candidates"])
                            for expected, cell in zip(truth, predicted)),
    }


def with_accuracy(counts):
    return {**counts, "accuracy": counts["correct"] / counts["samples"],
            "top3_accuracy": counts["top3_correct"] / counts["samples"]}


def draw_confusion_matrix(matrix, unknown, path):
    size, left, top = 29, 86, 116
    right, bottom = left + 26 * size, top + 26 * size
    image = np.empty((bottom + 56, right + 86, 3), np.uint8)
    cv.rectangle(image, (0, 0), (image.shape[1]-1, image.shape[0]-1), NAVY, cv.FILLED)

    def label(value, x, y, scale=0.46, color=WHITE, stroke=1):
        cv.putText(image, value, (x, y), cv.FONT_HERSHEY_SIMPLEX, scale, color, stroke, cv.LINE_AA)

    label("T3  |  Letter confusion matrix", 24, 37, 0.83, WHITE, 2)
    label("Rows: ground truth   /   Columns: prediction   /   Orange: error", 24, 64, 0.56, CYAN)
    label("?", right + 13, top - 8, 0.54, AMBER)
    maximum = max(1, int(matrix.max()))
    for i, character in enumerate(ALPHABET):
        label(character, left + i*size + 8, top - 8, 0.54, CYAN)
        label(character, left - 26, top + i*size + 19, 0.54, CYAN)
        for j, count in enumerate([*matrix[i], unknown[i]]):
            x, y = left + j*size, top + i*size
            fill = PANEL
            if count and i == j:
                light = 0.26 + 0.57 * np.sqrt(count / maximum)
                fill = tuple(int(level * light) for level in EMERALD)
            elif count:
                fill = (43, 82, 160)
            cv.rectangle(image, (x, y), (x+size-2, y+size-2), fill, cv.FILLED)
            if count:
                label(str(count), x + (5 if count > 9 else 9), y + 18, 0.41)
    label("The ? column counts unreadable results outside the A-Z matrix.", 24, bottom + 30,
          0.50, MUTED)
    success, data = cv.imencode(".png", image)
    if not success:
        raise OSError("Could not encode confusion matrix.")
    path.write_bytes(data.tobytes())


def run_experiments(words, ground_truth_file, output, confusion_image, *,
                    confidence=MIN_CONFIDENCE, margin=MIN_MARGIN):
    template_bank()
    fixtures = json.loads(ground_truth_file.read_text(encoding="utf-8"))
    report = {"datasets": {}, "preprocessing": [], "opencv_version": cv.__version__,
              "numpy_version": np.__version__, "confidence_threshold": confidence,
              "minimum_margin": margin, "configured_words": words}
    fixed_regions = {}
    confusion = np.zeros((26, 26), dtype=np.int32)
    unknown = np.zeros(26, dtype=np.int32)
    errors = []
    for name in (*fixtures, "independent_synthetic"):
        entry = {}
        if name == "independent_synthetic":
            truth, gray = independent_samples()
            predicted = read_fixed_cells(gray, truth.shape, confidence=confidence, margin=margin)
        else:
            path = ROOT / name
            if not path.is_file():
                report["datasets"][name] = {"skipped": "Ground-truth image is unavailable."}
                continue
            frame = read_image(path)
            if frame is None:
                raise ValueError(f"Cannot decode {path}")
            processed = process_grid_frame(frame)
            grid = processed["grid"]
            if grid is None:
                raise ValueError(f"No grid detected in {path}")
            truth = np.array([list(row) for row in fixtures[name]])
            runs = [solve_grid(grid, words, confidence=confidence, margin=margin) for _ in range(5)]
            solution = runs[-1]
            if solution["matrix"].shape != truth.shape:
                raise ValueError(f"Wrong dimensions in {path}: {solution['matrix'].shape}")
            orientation = solution["orientation"]
            rectified = np.ascontiguousarray(np.rot90(grid["rectified"], orientation // 90))
            gray = cv.cvtColor(rectified, cv.COLOR_BGR2GRAY)
            predicted = solution["oriented_cells"].ravel()
            truth_in_source = np.rot90(truth, -(orientation // 90))
            reference = np.empty(truth_in_source.shape, dtype=object)
            for position in np.ndindex(reference.shape):
                reference[position] = {"letter": truth_in_source[position], "quality": "confident"}
            expected_words = search_words(reference, words, grid["neighbor_map"], 0)
            entry = {"orientation_ccw": orientation, "orientation_ambiguous": solution["ambiguous"],
                     "detection_ms": round(processed["detection_ms"], 3),
                     "median_recognition_ms": round(median(s["recognition_ms"] for s in runs), 3),
                     "median_word_search_ms": round(median(s["search_ms"] for s in runs), 3),
                     "matrix": ["".join(row) for row in solution["matrix"]],
                     "words": solution["words"]}
            for word, result in entry["words"].items():
                truth_paths = expected_words[word]["exact"]
                result["ground_truth_occurrences"] = len(truth_paths)
                result["correct_paths"] = sum(
                    "".join(truth_in_source[pos] for pos in occ["cells"]) == word
                    for occ in result["exact"] + result["tolerant"])
        baseline = read_fixed_cells(gray, truth.shape, use_features=False,
                                    confidence=confidence, margin=margin)
        entry["shape"] = truth.shape
        entry["with_features"] = with_accuracy(accuracy_counts(truth.ravel(), predicted))
        entry["ncc_only"] = with_accuracy(accuracy_counts(truth.ravel(), baseline))
        fixed_regions[name] = (truth, gray)
        report["datasets"][name] = entry
        for pos, cell in zip(np.ndindex(truth.shape), predicted):
            expected = truth[pos]
            actual = cell["letter"]
            row = ALPHABET.index(expected)
            if actual == "?":
                unknown[row] += 1
            else:
                confusion[row, ALPHABET.index(actual)] += 1
            if actual != expected:
                errors.append({"source": name, "cell": pos, "expected": expected,
                               "prediction": actual, "quality": cell["quality"],
                               "candidates": cell["candidates"]})

    rng = np.random.default_rng(42)
    conditions = {}
    for truth, gray in fixed_regions.values():
        cases = (("Unmodified", gray), *noise_and_blur_cases(gray, rng),
                 ("Lighting gradient (0.30 to 1.00)", uneven_lighting(gray)))
        for condition, degraded in cases:
            conditions.setdefault(condition, []).append((truth, degraded))
    for condition, samples in conditions.items():
        for method in (None, *FILTERS):
            for threshold in THRESHOLDS:
                totals = {"samples": 0, "correct": 0, "top3_correct": 0}
                times = []
                for truth, degraded in samples:
                    cells, elapsed = timed_call(partial(read_fixed_cells, confidence=confidence,
                                                       margin=margin), degraded, truth.shape,
                                                method, threshold)
                    for key, count in accuracy_counts(truth.ravel(), cells).items():
                        totals[key] += count
                    times.append(elapsed)
                report["preprocessing"].append(
                    {"condition": condition, "filter": method or "none", "threshold": threshold,
                     **with_accuracy(totals), "median_batch_ms": round(median(times), 3)})
    for mode in ("with_features", "ncc_only"):
        valid = [entry[mode] for entry in report["datasets"].values() if mode in entry]
        report[mode] = with_accuracy({key: sum(entry[key] for entry in valid)
                                      for key in ("samples", "correct", "top3_correct")})
    report["confusion_matrix"] = {"order": ALPHABET, "counts": confusion.tolist(),
                                  "unknown_by_true_letter": unknown.tolist()}
    report["errors"] = errors
    pairs = Counter((item["expected"], item["prediction"]) for item in errors)
    report["most_common_errors"] = [{"expected": expected, "prediction": prediction, "count": n}
                                     for (expected, prediction), n in pairs.most_common()]
    output.parent.mkdir(parents=True, exist_ok=True)
    confusion_image.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    draw_confusion_matrix(confusion, unknown, confusion_image)
    print(f"Saved evaluation to {output} and {confusion_image}")


def make_recognition_display(processed, fps, status, debug, message):
    width, height = WINDOW_SIZE
    display = np.empty((height, width, 3), np.uint8)
    cv.rectangle(display, (0, 0), (width-1, height-1), NAVY, cv.FILLED)
    retrying = status.startswith("Retrying")
    frame = processed["original"] if processed else None
    solution = processed["solution"] if processed and not retrying else None
    grid = processed["grid"] if solution else None

    def label(value, x, y, scale=0.54, color=WHITE, stroke=1, limit=None):
        face = cv.FONT_HERSHEY_SIMPLEX
        if limit is not None and cv.getTextSize(value, face, scale, stroke)[0][0] > limit:
            while value and cv.getTextSize(value + "...", face, scale, stroke)[0][0] > limit:
                value = value[:-1]
            value += "..."
        cv.putText(display, value, (x, y), face, scale, color, stroke, cv.LINE_AA)

    def panel(x, y, w, h):
        cv.rectangle(display, (x, y), (x+w-1, y+h-1), PANEL, cv.FILLED)

    def image_panel(image, x, y, w, h, placeholder, outline=False):
        panel(x, y, w, h)
        if image is None:
            label(placeholder, x+16, y+h//2, 0.53, MUTED, limit=w-32)
            return
        ih, iw = image.shape[:2]
        scale = min(w / iw, h / ih)
        size = (max(1, round(iw*scale)), max(1, round(ih*scale)))
        preview = cv.resize(image, size, interpolation=cv.INTER_LINEAR)
        if outline and grid:
            draw_frame_outline(preview, grid["corners"], image.shape)
        left, top = x+(w-size[0])//2, y+(h-size[1])//2
        display[top:top+size[1], left:left+size[0]] = preview

    def matrix_panel(x, y, w, h):
        panel(x, y, w, h)
        if solution is None:
            label("Waiting for a grid", x+16, y+h//2, 0.54, MUTED)
            return
        cells = solution["oriented_cells"]
        rows, cols = cells.shape
        step = min(31, (w-18)//cols, (h-13)//rows)
        x += (w-cols*step)//2
        y += (h-rows*step)//2
        scale = min(0.64, step * 0.027)
        for (row, col), cell in np.ndenumerate(cells):
            quality = cell["quality"]
            color = WHITE if quality == "confident" else AMBER if quality == "uncertain" else RED
            xx, yy = x+col*step, y+row*step
            fill = (64, 46, 34) if quality == "confident" else (57, 55, 53)
            cv.rectangle(display, (xx+1, yy+1), (xx+step-1, yy+step-1), fill, cv.FILLED)
            label(cell["letter"], xx+round(step*0.25), yy+round(step*0.73), scale, color)

    def state_label(y):
        totals = {state: 0 for state in (EXACT_FOUND, UNCERTAIN_FOUND, NOT_FOUND)}
        if solution:
            for result in solution["words"].values():
                totals[result["status"]] += 1
        x = 20
        for state, name, color in ((EXACT_FOUND, "Exact", EMERALD),
                                   (UNCERTAIN_FOUND, "Uncertain", AMBER),
                                   (NOT_FOUND, "Missing", RED)):
            label(f"{name} {totals[state]}", x, y, 0.50, color)
            x += 125

    label(TITLE, 20, 33, 0.82, WHITE, 2)
    label("T3 / LETTER RECOGNITION & WORD SEARCH", 20, 58, 0.49, VIOLET)
    label("DEBUG VIEW" if debug else "LIVE VIEW", 1030, 31, 0.56, CYAN)
    fps_text = f"{fps:.1f} FPS" if fps is not None else "-- FPS"
    resolution = f"{frame.shape[1]} x {frame.shape[0]}" if frame is not None else "--"
    label(f"{fps_text}    |    {resolution}", 943, 57, 0.51, CYAN, limit=217)
    cv.line(display, (20, 71), (1160, 71), DIVIDER, 1)
    state_label(98)
    if grid:
        info = f'{grid["rows"]} x {grid["cols"]} grid  |  {len(grid["cell_map"])} cells'
        label(info, 365, 98, 0.52, EMERALD)
        orientation = f'Reading {solution["orientation"]} deg CCW'
        if solution["ambiguous"]:
            orientation += " (ambiguous)"
        label(orientation, 659, 98, 0.51, AMBER if solution["ambiguous"] else VIOLET)
    else:
        label("No Grid Detected" if frame is not None else "Waiting for frames",
              365, 98, 0.52, RED if frame is not None else MUTED)
    label(status, 986, 98, 0.50, AMBER if retrying or status == "Paused" else CYAN, limit=174)

    if debug:
        label("Original / corners", 20, 126, color=EMERALD)
        label("Rectified grid (T2 coordinates)", 600, 126, color=CYAN)
        image_panel(frame, 20, 135, 560, 220, "Waiting for frames", outline=True)
        image_panel(grid["rectified"] if grid else None, 600, 135, 560, 220, "No grid to rectify")
        label("Reading matrix", 20, 379, color=VIOLET)
        label("Recognition inspection  /  T2 cell coordinates", 600, 379, color=VIOLET)
        matrix_panel(20, 388, 560, 244)
        panel(600, 388, 560, 244)
        if solution is None:
            label("No cells to inspect", 616, 508, color=MUTED)
        else:
            cells = solution["cells"]
            inspected = sorted(np.ndindex(cells.shape),
                               key=lambda pos: (cells[pos]["quality"] != "unknown",
                                                cells[pos]["quality"] == "confident",
                                                cells[pos]["margin"]))[:4]
            for i, pos in enumerate(inspected):
                item = cells[pos]
                y = 400+i*55
                glyph = item["normalized"]
                if glyph is not None:
                    tile = cv.resize(glyph, (42, 42), interpolation=cv.INTER_NEAREST)
                    display[y:y+42, 613:655] = cv.cvtColor(tile, cv.COLOR_GRAY2BGR)
                color = RED if item["quality"] == "unknown" else (
                    AMBER if item["quality"] == "uncertain" else WHITE)
                label(f'{pos}   {item["letter"]}   {item["quality"]}', 671, y+15, 0.5, color)
                candidates = "   ".join(f'{c["letter"]} {c["score"]:.2f}' for c in item["candidates"])
                label(candidates or "No reliable glyph", 671, y+36, 0.49, MUTED)
    else:
        label("Source frame", 20, 126, color=CYAN)
        label("Reading matrix", 672, 126, color=VIOLET)
        label("Target words", 998, 126, color=EMERALD)
        image_panel(frame, 20, 135, 632, 496, "Waiting for frames", outline=True)
        matrix_panel(672, 135, 310, 496)
        panel(998, 135, 162, 496)
        if solution:
            for i, (word, result) in enumerate(solution["words"].items()):
                y = 160 + i*43
                if i == 10 and len(solution["words"]) > 11:
                    label(f'+ {len(solution["words"])-10} more', 1009, y, 0.50, MUTED)
                    break
                name, color = {EXACT_FOUND: ("Exact", EMERALD),
                               UNCERTAIN_FOUND: ("Uncertain", AMBER),
                               NOT_FOUND: ("Missing", RED)}[result["status"]]
                label(word, 1009, y, 0.52, WHITE, limit=139)
                label(name, 1009, y+17, 0.46, color)
        else:
            label("No results", 1009, 160, 0.51, MUTED)

    cv.line(display, (20, 647), (1160, 647), DIVIDER, 1)
    if processed:
        preprocess_ms = sum(processed["times_ms"].values())
        timings = [
            f"Preprocess {preprocess_ms:.2f} ms",
            f'Detect {processed["detection_ms"]:.2f} ms',
            f'Recognize {solution["recognition_ms"]:.2f} ms' if solution else "Recognize --",
            f'Search {solution["search_ms"]:.2f} ms' if solution else "Search --",
        ]
        for x, timing in zip((20, 255, 475, 708), timings):
            label(timing, x, 671, 0.52, CYAN, limit=208)
    label(message, 20, 699, 0.50, RED if "failed" in message else MUTED, limit=1140)
    cv.line(display, (20, 712), (1160, 712), DIVIDER, 1)
    label("Q  Quit      P  Pause / Resume      S  Save Original      D  Toggle Debug",
          20, 738, 0.53)
    label("White: confident    Amber: uncertain    Red: unreadable", 680, 738, 0.47, MUTED)
    return display


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", help="Camera index, video file, or image folder (default: 0)")
    mode.add_argument("--experiments", action="store_true", help="Run the labelled evaluation")
    parser.add_argument("--words", type=Path, default=ROOT / "Examples" / "words.txt")
    parser.add_argument("--snapshots", type=Path, default=ROOT / "snapshots")
    parser.add_argument("--confidence", type=float, default=MIN_CONFIDENCE,
                        help="Minimum adjusted similarity for a confident letter")
    parser.add_argument("--margin", type=float, default=MIN_MARGIN,
                        help="Minimum difference between first and second place")
    parser.add_argument("--ground-truth", type=Path, default=ROOT / "T3_ground_truth.json")
    parser.add_argument("--output", type=Path, default=ROOT / "T3_evaluation.json")
    parser.add_argument("--confusion-image", type=Path, default=ROOT / "T3_confusion_matrix.png")
    args = parser.parse_args()
    if not (0.30 <= args.confidence <= 1 and 0 <= args.margin <= 1):
        parser.error("--confidence must be between 0.30 and 1, and --margin between 0 and 1.")
    try:
        words = load_words(args.words)
        template_bank()
        if args.experiments:
            run_experiments(words, args.ground_truth, args.output, args.confusion_image,
                            confidence=args.confidence, margin=args.margin)
        else:
            value = args.source if args.source is not None else "0"
            source = int(value) if value.isascii() and value.isdecimal() else Path(value)
            process = partial(process_frame, words=words, confidence=args.confidence,
                              margin=args.margin)
            run_live(source, "gaussian", "adaptive", args.snapshots, process=process,
                     render=make_recognition_display, window_title=WINDOW_TITLE,
                     window_size=WINDOW_SIZE)
    except (OSError, ValueError, cv.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
