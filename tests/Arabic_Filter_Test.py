"""B1: which filter and which threshold read Arabic letters best?

Only a measurement. The application does not use this file, and it changes nothing.

Run:  python -m ar_wordsearch.Arabic_Filter_Test
Out:  B1_filter_comparison.csv
"""

import csv
from pathlib import Path

import cv2 as cv
import numpy as np

from ar_wordsearch.Arabic_Letters import (
    CELL, LETTERS, ROOT, available_fonts, cut_cells, degrade, describe, draw_board, read_letters,
)

GRID = 14        # 14 x 14 = 196 letters: every letter appears 7 times on each page
STEP = 86        # cell size of the clean page, before it is made worse

METHODS = ("Sharpen + Otsu (ours)", "Otsu only", "Gaussian", "Median", "Bilateral", "Adaptive")
CONDITIONS = {   # name: (cell size in pixels, blur, shadow)
    "clear": (48, 0.0, False),
    "light blur": (48, 1.2, False),
    "small cell": (24, 0.6, False),
    "shadow": (48, 0.5, True),
}


def prepare(cell, method):
    """Return the cell after one filter, already black and white. Black = ink."""
    height, width = cell.shape
    dy, dx = max(1, round(height * 0.07)), max(1, round(width * 0.07))
    gray = cv.resize(cell[dy:height-dy, dx:width-dx], (CELL, CELL), interpolation=cv.INTER_CUBIC)
    if method == "Gaussian":
        gray = cv.GaussianBlur(gray, (5, 5), 0)
    elif method == "Median":
        gray = cv.medianBlur(gray, 5)
    elif method == "Bilateral":
        gray = cv.bilateralFilter(gray, 7, 40, 3)
    if method != "Otsu only":                      # the same sharpening for every other method
        soft = cv.GaussianBlur(gray, (0, 0), 2)
        gray = cv.GaussianBlur(cv.addWeighted(gray, 4, soft, -3, 0), (3, 3), 0)
    if method == "Adaptive":
        return cv.adaptiveThreshold(gray, 255, cv.ADAPTIVE_THRESH_GAUSSIAN_C, cv.THRESH_BINARY_INV, 31, 12)
    level, _ = cv.threshold(gray, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    level += 0.10 * (np.percentile(gray, 90) - level)
    return np.uint8(gray <= level) * 255


def split(mask):
    """The same body / dots rules as `separate`, starting from a ready black and white picture."""
    count, labels, stats, centers = cv.connectedComponentsWithStats(mask, connectivity=8)
    pieces = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        on_edge = x == 0 or y == 0 or x + w == CELL or y + h == CELL
        line = on_edge and (min(w, h) <= 6 or min(w, h) > 0.9 * CELL)
        if area >= 8 and not line:
            offset = np.sum((centers[label] / CELL - 0.5) ** 2)
            pieces.append((area / (1 + 6 * offset), area, label))
    if not pieces:
        return None
    _, body_area, body_label = max(pieces)
    if body_area < 0.008 * CELL * CELL:
        return None
    body = np.uint8(labels == body_label) * 255
    stroke = 2 * cv.distanceTransform(body, cv.DIST_L2, 3).max()
    dots = np.zeros_like(body)
    for _, area, label in pieces:
        if label != body_label and 0.10 * stroke ** 2 <= area <= 0.60 * body_area:
            dots[labels == label] = 255
    return body, dots


def family(font):
    return Path(font[0]).stem[:5].lower()


def accuracy(method, condition, fonts):
    """Percent of letters read correctly. A font is never tested with its own family in the templates."""
    pixels, blur, shadow = CONDITIONS[condition]
    rng = np.random.default_rng(5)                 # the same pages for every method
    correct = total = 0
    for font in (font for font in fonts if font[0] != "sans"):
        others = tuple(other for other in fonts if family(other) != family(font))
        board = np.array([LETTERS[i % 28] for i in rng.permutation(GRID * GRID)]).reshape(GRID, GRID)
        page = degrade(draw_board(board, font), STEP, pixels, blur, rng)
        if shadow:                                 # the light falls from 100% to 35% across the page
            page = np.uint8(page * np.linspace(1, 0.35, page.shape[1])[None])
        parts = [split(prepare(cell, method)) for cell in cut_cells(page, GRID)]
        items = [describe(*part) if part else None for part in parts]
        for real, cell in zip(board.flat, read_letters(items, others)):
            total += 1
            correct += cell["letter"] == real
    return 100 * correct / total


def main():
    fonts = available_fonts()
    rows = []
    print("Method".ljust(24) + "".join(name.rjust(12) for name in CONDITIONS))
    for method in METHODS:
        values = [accuracy(method, condition, fonts) for condition in CONDITIONS]
        rows.append([method, *(round(value, 1) for value in values)])
        print(method.ljust(24) + "".join(f"{value:11.1f}%" for value in values))
    output = ROOT / "B1_filter_comparison.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        csv.writer(file).writerows([["method", *CONDITIONS], *rows])
    print(f"Saved {output.name}")


if __name__ == "__main__":
    main()
