
import argparse
import json
import os
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from .T1_Video_Preprocessing import IMAGE_SUFFIXES, ROOT, TITLE, read_image, run_live
from .T2_Grid_Detection import build_cell_maps, homography
from .T3_Recognition_Search import (
    ALPHABET, CANVAS, EXACT_FOUND, INK_SIZE, UNCERTAIN_FOUND, extract_glyph, hole_count, match_glyphs,
    normalized_vectors, search_words,
)
from .T4_Tracking import TRACK, GridTracker, letters, matrix_preview, vote_cells
from .T5_AR_Integration import WINDOW_SIZE, ARSolver, make_final_display


LETTERS = "ابتثجحخدذرزسشصضطظعغفقكلمنهوي"

# Letters in one group share (almost) the same body. Only the dots tell them apart.
GROUPS = ("ا", "بتث", "جحخ", "دذ", "رز", "سش", "صض", "طظ", "عغ",
          "ف", "ق", "ك", "ل", "م", "ن", "ه", "و", "ي")

# letter: (number of dots, side). Letters that are not listed have no dots.
# The dot of ظ is beside its stem, so its height changes between fonts: None = any side.
DOTS = {"ب": (1, "below"), "ت": (2, "above"), "ث": (3, "above"), "ج": (1, "below"), "خ": (1, "above"),
        "ذ": (1, "above"), "ز": (1, "above"), "ش": (3, "above"), "ض": (1, "above"), "ظ": (1, None),
        "غ": (1, "above"), "ف": (1, "above"), "ق": (2, "above"), "ن": (1, "above"), "ي": (2, "below")}
KAF = "ك"                 # its small inner mark is not a dot, but it is a separate piece of ink

# Spelling variants that are written with one of the 28 basic letters.
SAME_LETTER = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ة": "ه", "ى": "ي", "ؤ": "و", "ئ": "ي",
                             "ـ": None, **{chr(code): None for code in range(0x064B, 0x0653)}})

DEFAULT_WORDS = ROOT / "words_ar.txt"
WINDOW_TITLE = f"{TITLE} | B1 Arabic"
CELL = 64     
#خصم عن كل نقطة ناقصة أو زايدة           
DOT_COST = 0.10           
#خصم إذا النقاط بالجهة الغلط
SIDE_COST = 0.16         
MIN_CONFIDENCE = 0.60
MIN_MARGIN = 0.06

FONT_FILES = ("arial.ttf", "arialbd.ttf", "tahoma.ttf", "tahomabd.ttf", "times.ttf", "timesbd.ttf",
              "segoeui.ttf", "segoeuib.ttf", "DejaVuSans.ttf", "DejaVuSans-Bold.ttf", "FreeSerif.ttf")
FONT_FOLDERS = (Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts", Path("/usr/share/fonts/truetype/dejavu"),
                Path("/usr/share/fonts/truetype/freefont"))


# 1. Words
def load_arabic_words(path):
    words = []
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        word = line.strip().translate(SAME_LETTER)
        if word and set(word) - set(LETTERS):
            raise ValueError(f"'{line.strip()}' has a character outside the 28 Arabic letters.")
        if word and word not in words:
            words.append(word)
    if not words:
        raise ValueError("The word file is empty.")
    return tuple(words)


# 2. Separate
def separate(cell):
    """Return (body, dots): two 64x64 masks, or None when the cell holds no letter."""
    gray = cv.cvtColor(cell, cv.COLOR_BGR2GRAY) if cell.ndim == 3 else cell
    height, width = gray.shape
    dy, dx = max(1, round(height * 0.07)), max(1, round(width * 0.07))
    gray = gray[dy:height-dy, dx:width-dx]                          # leave the grid lines outside
    if min(gray.shape) < 6:
        return None
    gray = cv.resize(gray, (CELL, CELL), interpolation=cv.INTER_CUBIC)
    low, high, _, _ = cv.minMaxLoc(gray)
    if high - low < 23:
        return None
    # Sharpen: a small blurred dot is fainter than the body and would vanish in the threshold.
    soft = cv.GaussianBlur(gray, (0, 0), 2)
    gray = cv.GaussianBlur(cv.addWeighted(gray, 4, soft, -3, 0), (3, 3), 0)
    level, _ = cv.threshold(gray, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    level += 0.10 * (np.percentile(gray, 90) - level)               # a little closer to the paper color
    mask = np.uint8(gray <= level) * 255
    count, labels, stats, centers = cv.connectedComponentsWithStats(mask, connectivity=8)
    pieces = []
    for label in range(1, count):
        x, y, w, h, area = stats[label]
        on_edge = x == 0 or y == 0 or x + w == CELL or y + h == CELL
        line = on_edge and (min(w, h) <= 6 or min(w, h) > 0.9 * CELL)
        if area < 8 or line:
            continue                                               # noise or a piece of the printed frame
        pieces.append((area, label))
    if not pieces:
        return None

    # The largest piece near the middle is the body.
    def importance(piece):
        offset = np.sum((centers[piece[1]] / CELL - 0.5) ** 2)
        return piece[0] / (1 + 6 * offset)

    body_area, body_label = max(pieces, key=importance)
    if body_area < 0.008 * CELL * CELL:
        return None
    body = np.uint8(labels == body_label) * 255
    # A real dot is not much smaller than the pen stroke. Tiny pieces are noise.
    stroke = 2 * cv.distanceTransform(body, cv.DIST_L2, 3).max()
    dots = np.zeros_like(body)
    for area, label in pieces:
        if label != body_label and 0.10 * stroke ** 2 <= area <= 0.60 * body_area:
            dots[labels == label] = 255
    return body, dots


def describe(body, dots):
    """Measure one letter: body picture, shape numbers, and the size and height of its dots."""
    #boundingRect اصغر مستطيل حوالين الجسم
    x, y, w, h = cv.boundingRect(body)
    scale = INK_SIZE / max(w, h)
    size = max(1, round(w * scale)), max(1, round(h * scale))
    small = cv.resize(body[y:y+h, x:x+w], size, interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
    canvas = np.zeros((CANVAS, CANVAS), np.uint8)
    left, top = (CANVAS - size[0]) // 2, (CANVAS - size[1]) // 2
    canvas[top:top+size[1], left:left+size[0]] = small
    _, _, stats, centers = cv.connectedComponentsWithStats(dots, connectivity=8)
    areas = stats[1:, cv.CC_STAT_AREA].astype(float)
    # Height of the dots relative to the body: 0 = top of the body, 1 = bottom of the body.
    level = (float(np.average(centers[1:, 1], weights=areas)) - y) / h if len(areas) else None
    return {"canvas": canvas, "aspect": np.log(w / h), "holes": min(2, hole_count(body)),
            "areas": areas, "heights": stats[1:, cv.CC_STAT_HEIGHT], "level": level}


def dot_unit(items):
    """Area of ONE dot on this sheet: most letters with dots have single, separate dots."""
    areas = [area for item in items if item is not None for area in item["areas"]]
    return float(np.median(areas)) if areas else 1.0


def count_dots(item, unit):
    """Blur or the font can glue dots together. Two glued dots are wide, three have two rows."""
    total = 0
    for area, height in zip(item["areas"], item["heights"]):
        if area < 1.4 * unit:
            total += 1
        else:
            total += 3 if height > 1.55 * np.sqrt(unit) and area > 1.8 * unit else 2
    return min(3, total)


def dot_side(item):
    """The dot of jim sits inside its bowl, below the top third of the body, so it counts as below."""
    return None if item["level"] is None else "above" if item["level"] < 0.36 else "below"


# 3. Read
@lru_cache(maxsize=32)
def open_font(path):
    return cv.FontFace(path)
#فتح ملف الخط

def has_arabic(path):
    """A font without Arabic draws the same empty box for every letter."""
    try:
        pictures = {draw_letter(letter, (path, 0), 40).tobytes() for letter in LETTERS}
        return len(pictures) == len(LETTERS)
    except (cv.error, ValueError):
        return False
#التاكد من ان ال font يقبل العربي

@lru_cache(maxsize=1)
def available_fonts():
    """OpenCV's own font in two weights, then the Arabic fonts found on this computer."""
    fonts = [("sans", 400), ("sans", 800)]
    for name in FONT_FILES:
        path = next((folder / name for folder in FONT_FOLDERS if (folder / name).is_file()), None)
        if path is not None and has_arabic(str(path)):
            fonts.append((str(path), 0))
    return tuple(fonts)

#هي مصدر أشكال الحروف. بدل ما نصوّر الحروف أو نجمع صور، منرسمها من الخطوط الموجودة بالجهاز
def draw_letter(letter, font, size=60):
    """Draw one letter, black on white, cropped tightly."""
    path, weight = font
    page = np.full((size * 3, size * 3), 255, np.uint8)
    cv.putText(page, letter, (size, 2 * size), 0, open_font(path), size, weight)
    x, y, w, h = cv.boundingRect(cv.bitwise_not(page))
    return page[y:y+h, x:x+w]

#بتخلي الحرف المرسوم يشبه خلية الورقة الحقيقية
def in_cell(glyph, step):
    """Put a letter in the middle of a white cell. A letter that is too large is reduced."""
    h, w = glyph.shape
    scale = min(1.0, 0.76 * step / max(h, w))
    if scale < 1:
        w, h = max(1, round(w * scale)), max(1, round(h * scale))
        glyph = cv.resize(glyph, (w, h), interpolation=cv.INTER_AREA)
    cell = np.full((step, step), 255, np.uint8)
    top, left = (step - h) // 2, (step - w) // 2
    cell[top:top+h, left:left+w] = glyph
    return cell


def body_vectors(canvases):
    """Blur the bodies before NCC, so a thin font and a bold font still look alike."""
    return normalized_vectors([cv.GaussianBlur(np.float32(canvas), (0, 0), 2) for canvas in canvases])


@lru_cache(maxsize=16)
def body_templates(fonts):
    """Body pictures of the 28 letters in every font, without their dots."""
    items = []
    for letter in LETTERS:
        for font in fonts:
            parts = separate(in_cell(draw_letter(letter, font, 80), 120))
            if parts is None:
                raise ValueError(f"The font {font[0]} cannot draw {letter}.")
            items.append(describe(*parts))
    return (body_vectors([item["canvas"] for item in items]),
            np.array([item["aspect"] for item in items]), np.array([item["holes"] for item in items]))


def read_letters(items, fonts=None, *, use_dots=True):
    """Turn described cells into T3-style records: letter, score, quality, three candidates."""
    fonts = fonts or available_fonts()
    empty = {"letter": "?", "score": 0.0, "margin": 0.0, "quality": "unknown", "candidates": [],
             "normalized": None, "group": None, "dots": 0, "side": None}
    results = [dict(empty) for _ in items]
    present = [i for i, item in enumerate(items) if item is not None]
    if not present:
        return results
    vectors, aspects, holes = body_templates(fonts)
    known = [items[i] for i in present]
    unit = dot_unit(known)

    # Step 1: the body. NCC with every template, minus a cost for a wrong width or hole count.
    #بتقارن كل خلية مع كل قالب، فبيطلع جدول: كل سطر خلية، وكل عمود قالب
    scores = body_vectors([item["canvas"] for item in known]) @ vectors.T
    scores -= np.minimum(0.16 * np.abs(np.array([[item["aspect"]] for item in known]) - aspects), 0.16)
    #holes الفراغ الابيض الي قد يوجد ضمن الحرف نفسة "و"
    scores -= 0.08 * np.abs(np.array([[item["holes"]] for item in known]) - holes)
    by_letter = scores.reshape(len(known), len(LETTERS), len(fonts)).max(axis=2)

    for row, index in enumerate(present):
        item = known[row]
        dots, side = count_dots(item, unit), dot_side(item)
        ranking, best_group = [], None
        for group in GROUPS:
            body = max(float(by_letter[row, LETTERS.index(letter)]) for letter in group)
            if best_group is None or body > best_group[0]:
                best_group = body, group
            # Step 2: the dots choose the letter inside the group.
            for letter in group:
                expected, expected_side = DOTS.get(letter, (0, None))
                cost = 0.0
                if letter == KAF:
                    cost = 0.0 if side == "below" or not dots else DOT_COST
                elif use_dots:
                    cost = DOT_COST * abs(dots - expected)
                    if dots and expected and expected_side and side != expected_side:
                        cost += SIDE_COST
                ranking.append((body - cost, letter, body))
        ranking.sort(key=lambda entry: -entry[0])
        score, letter, _ = ranking[0]
        margin = score - ranking[1][0]
        quality = ("unknown" if score < 0.30 else
                   "confident" if score >= MIN_CONFIDENCE and margin >= MIN_MARGIN else "uncertain")
        results[index] = {
            "letter": "?" if quality == "unknown" else letter, "score": score, "margin": margin,
            "quality": quality, "normalized": item["canvas"],
            "candidates": [{"letter": name, "score": value, "ncc": body} for value, name, body in ranking[:3]],
            "group": best_group[1], "dots": dots, "side": side}
    return results


def read_arabic_cells(grid, turns, visible=None):
    """Read all cells of a T2 grid for each quarter-turn. Same output shape as T3's reader."""
    shape = grid["rows"], grid["cols"]
    parts = [separate(grid["cell_map"][position]["image"]) if visible is None or visible[position] else None
             for position in np.ndindex(shape)]
    readings = []
    for turn in turns:
        items = [describe(np.ascontiguousarray(np.rot90(part[0], turn)),
                          np.ascontiguousarray(np.rot90(part[1], turn))) if part else None for part in parts]
        records = np.empty(len(items), dtype=object)
        records[:] = read_letters(items)
        readings.append(records.reshape(shape))
    return readings


#4. Tracker
class ArabicTracker(GridTracker):
    """T4's tracker. Only the reading step differs: it uses the Arabic reader."""

    def read_cells(self, frame, corners, visible, update):
        start = perf_counter()
        rows, cols, size = (self.grid[key] for key in ("rows", "cols", "cell_size"))
        forward = homography(corners, cols * size, rows * size)
        flat = cv.warpPerspective(frame, forward, (cols * size, rows * size))
        cells, _ = build_cell_maps(flat, np.linalg.inv(forward), rows, cols, size)
        grid = {**self.grid, "cell_map": cells}
        self.counts["recognitions"] += 1
        if self.first_read is None:
            # Which way is the paper turned? The turn that finds the most words wins.
            ranking = []
            readings = read_arabic_cells(grid, range(4), visible)
            for turn, reading in enumerate(readings):
                results = search_words(reading, self.words, grid["neighbor_map"])
                states = [result["status"] for result in results.values()]
                ranking.append((states.count(EXACT_FOUND), states.count(UNCERTAIN_FOUND),
                                float(np.mean([cell["score"] for cell in reading.flat])), -turn))
            self.counts["word_search_calls"] += 4
            best = max(ranking)
            self.first_read = {"turn": -best[3], "ambiguous": best[0] == 0}
            sample = readings[-best[3]]
        else:
            sample = read_arabic_cells(grid, (self.first_read["turn"],), visible)[0]
        self.votes.append(sample)
        update["detail"] = f"Accepted reading {len(self.votes)} of {self.vote_frames}"

        if len(self.votes) == self.vote_frames:
            stable = vote_cells(self.votes)
            turn = self.first_read["turn"]
            oriented = np.rot90(stable, turn)
            indices = np.rot90(np.arange(rows * cols).reshape(rows, cols), turn)
            self.solution = {
                "cells": stable, "oriented_cells": oriented, "matrix": letters(oriented),
                "orientation": turn * 90, "ambiguous": self.first_read["ambiguous"],
                "t2_indices": np.stack(np.unravel_index(indices, (rows, cols)), axis=-1),
                # T3's search already tries 8 directions, so right-to-left needs nothing new.
                "words": search_words(stable, self.words, grid["neighbor_map"]),
                "preview": matrix_preview(oriented)}
            self.counts["word_search_calls"] += 1
            self.counts["word_updates"] += 1
            self.votes.clear()
            self.first_read = None
            self.state = TRACK
            update["new"] = True
            update["detail"] = "Temporal vote complete"
        update["times"]["Read"] = (perf_counter() - start) * 1000


class ArabicSolver(ARSolver):
    """T5's solver with the Arabic tracker. Lines, colors and hand masking are T5's own."""

    def __init__(self, words, mirror=False):
        super().__init__(words, mirror)
        self.tracker = ArabicTracker(words)


#5. Window
def arabic_display(update, fps, status, debug, message):
    """OpenCV writes left to right, so each word is reversed only for the screen."""
    if update and update.get("solution"):
        solution = update["solution"]
        update = {**update, "colors": {word[::-1]: color for word, color in update["colors"].items()},
                  "solution": {**solution, "words": {word[::-1]: result
                                                     for word, result in solution["words"].items()}}}
    return make_final_display(update, fps, status, debug, message)


def run_picture(path, solver):
    """Show one picture again and again, to try B1 without a camera."""
    frame = read_image(path)
    if frame is None:
        raise ValueError(f"Cannot decode {path}")
    debug = False
    cv.namedWindow(WINDOW_TITLE, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
    cv.resizeWindow(WINDOW_TITLE, *WINDOW_SIZE)
    try:
        while True:
            cv.imshow(WINDOW_TITLE, arabic_display(solver.process(frame), None, "Image", debug, ""))
            key = chr(cv.waitKey(30) & 0xFF).lower()
            if key == "q" or cv.getWindowProperty(WINDOW_TITLE, cv.WND_PROP_VISIBLE) < 1:
                return
            if key == "d":
                debug = not debug
            elif key == "r":
                solver.reset()
    finally:
        cv.destroyAllWindows()


#  Test sheet and experiments
def make_board(size, words, seed):
    """Hide the words on straight lines in the 8 directions, then fill with random letters."""
    rng = np.random.default_rng(seed)
    board = np.full((size, size), "")
    steps = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    for word in words:
        for _ in range(5000):
            dy, dx = steps[rng.integers(8)]
            row, col = rng.integers(0, size, 2)
            path = [(int(row + i * dy), int(col + i * dx)) for i in range(len(word))]
            if all(0 <= r < size and 0 <= c < size for r, c in path) and all(
                    board[cell] in ("", letter) for cell, letter in zip(path, word)):
                for cell, letter in zip(path, word):
                    board[cell] = letter
                break
        else:
            raise ValueError(f"Could not place a word on a {size}x{size} grid.")
    for position in np.ndindex(board.shape):
        if board[position] == "":
            board[position] = LETTERS[rng.integers(28)]
    return board


def draw_board(board, font, step=86):
    """Draw only the letters, each one in the middle of its cell."""
    glyphs = {letter: in_cell(draw_letter(letter, font, round(step * 0.80)), step) for letter in set(board.flat)}
    return np.vstack([np.hstack([glyphs[letter] for letter in row]) for row in board])


def draw_sheet(board, words, font):
    """An A4 page: framed letters, then the word list (written right to left)."""
    step = 1040 // board.shape[1]
    grid = draw_board(board, font, step)
    page = np.full((1754, 1240), 255, np.uint8)
    top, left = 230, (1240 - grid.shape[1]) // 2
    page[top:top+grid.shape[0], left:left+grid.shape[1]] = grid
    cv.rectangle(page, (left, top), (left + grid.shape[1], top + grid.shape[0]), 0, 7)
    face = open_font("sans")
    cv.putText(page, "ARABIC WORD SEARCH", (300, 150), 0, face, 62, 700)
    for i, word in enumerate(words):
        cv.putText(page, " ".join(word[::-1]), (890 - (i % 3) * 370, 1390 + (i // 3) * 80), 0, face, 44, 500)
    return cv.cvtColor(page, cv.COLOR_GRAY2BGR)


def make_sheet(output, words, size, seed, font):
    """Hide every word except the last one, and save the page with its solution."""
    board = make_board(size, words[:-1] if len(words) > 1 else words, seed)
    success, data = cv.imencode(".png", draw_sheet(board, words, font))
    if not success:
        raise OSError("Could not encode the sheet.")
    output.write_bytes(data.tobytes())
    output.with_suffix(".json").write_text(json.dumps(
        {"rows": ["".join(row) for row in board], "words": words}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {output} and its solution {output.with_suffix('.json').name}")


def degrade(page, step, cell_pixels, blur, rng):
    """Shrink the page to a camera-like cell size, then add blur and noise."""
    scale = cell_pixels / step
    small = cv.resize(page, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    if blur:
        small = cv.GaussianBlur(small, (0, 0), blur)
    return np.clip(small + rng.normal(0, 5, small.shape), 0, 255).astype(np.uint8)


def cut_cells(page, size):
    edges = np.rint(np.linspace(0, page.shape[0], size + 1)).astype(int)
    return [page[edges[r]:edges[r+1], edges[c]:edges[c+1]] for r in range(size) for c in range(size)]


def confusion_picture(counts, path):
    """Rows: real letter. Columns: letter that was read."""
    step, edge = 30, 60
    image = np.full((edge + 28 * step + 20, edge + 28 * step + 20, 3), 255, np.uint8)
    face = open_font("sans")
    totals = {real: sum(counts[real, read] for read in LETTERS) for real in LETTERS}
    for i, real in enumerate(LETTERS):
        cv.putText(image, real, (20, edge + i * step + 21), (90, 60, 20), face, 20, 600)
        cv.putText(image, real, (edge + i * step + 7, 42), (90, 60, 20), face, 20, 600)
        for j, read in enumerate(LETTERS):
            x, y, count = edge + j * step, edge + i * step, counts[real, read]
            share = count / max(1, totals[real])
            fill = (245, 245, 245) if not count else (120, 190, 90) if i == j else (
                90, 140 - int(60 * min(1, 5 * share)), 240)
            cv.rectangle(image, (x, y), (x + step - 2, y + step - 2), fill, cv.FILLED)
            if count:
                cv.putText(image, str(count), (x + 3, y + 19), (20, 20, 20), face, 11, 500)
    success, data = cv.imencode(".png", image)
    if success:
        path.write_bytes(data.tobytes())


def run_experiments(output, picture):
    """Every font is tested with a bank that does NOT contain its family, for Arabic and for English."""
    def family(font):
        return Path(font[0]).stem[:5].lower()

    fonts = available_fonts()
    tested = [font for font in fonts if font[0] != "sans"] or list(fonts)
    size = 14
    report = {"fonts": [Path(font[0]).name for font in fonts], "conditions": [], "cell_size_sweep": []}
    counts, reasons = Counter(), Counter()

    def measure(cell_pixels, blur, collect=False):
        rng = np.random.default_rng(7)
        row = {"cell_pixels": cell_pixels, "blur_sigma": blur}
        tally = Counter()
        for number, font in enumerate(tested):
            others = tuple(other for other in fonts if family(other) != family(font))
            arabic = np.array([LETTERS[i % 28] for i in rng.permutation(size * size)]).reshape(size, size)
            page = degrade(draw_board(arabic, font), 86, cell_pixels, blur, rng)
            parts = [separate(cell) for cell in cut_cells(page, size)]
            items = [describe(*part) if part else None for part in parts]
            for real, cell in zip(arabic.flat, read_letters(items, others)):
                tally["cells"] += 1
                tally["arabic"] += cell["letter"] == real
                tally["top3"] += any(c["letter"] == real for c in cell["candidates"])
                right_dots = cell["dots"] == DOTS.get(real, (0,))[0] or real == KAF
                tally["dots"] += cell["quality"] != "unknown" and right_dots
                if cell["letter"] != real:
                    same_body = any(real in group and cell["letter"] in group for group in GROUPS)
                    tally["dot_errors"] += same_body
                if collect:
                    counts[real, cell["letter"]] += 1
                    if cell["letter"] != real:
                        reasons["same body, wrong dots" if same_body else
                                "wrong body, right dots" if right_dots else "wrong body and dots"] += 1
            for real, cell in zip(arabic.flat, read_letters(items, others, use_dots=False)):
                tally["body_only"] += cell["letter"] == real
            english = np.array([ALPHABET[i % 26] for i in rng.permutation(size * size)]).reshape(size, size)
            page = degrade(draw_board(english, font), 86, cell_pixels, blur, rng)
            for real, cell in zip(english.flat, match_glyphs([extract_glyph(c) for c in cut_cells(page, size)])):
                tally["english"] += cell["letter"] == real
        total = tally["cells"]
        row.update(cells=total, arabic_accuracy=round(tally["arabic"] / total, 4),
                   arabic_top3=round(tally["top3"] / total, 4),
                   arabic_without_dots=round(tally["body_only"] / total, 4),
                   dot_count_accuracy=round(tally["dots"] / total, 4),
                   errors=total - tally["arabic"], errors_from_dots_only=tally["dot_errors"],
                   english_accuracy=round(tally["english"] / total, 4))
        return row

    for name, pixels, blur in (("clear", 48, 0.0), ("light blur", 48, 1.2), ("strong blur", 48, 2.4),
                               ("small", 24, 0.6)):
        report["conditions"].append({"condition": name, **measure(pixels, blur, collect=True)})
    for pixels in (48, 40, 32, 28, 24, 20, 18, 16, 14, 12, 10):
        report["cell_size_sweep"].append(measure(pixels, 0.5))
    smallest = None
    for row in report["cell_size_sweep"]:                   # stop at the first size that fails
        if row["dot_count_accuracy"] < 0.95:
            break
        smallest = row["cell_pixels"]
    report["smallest_cell_with_95_percent_dots"] = smallest
    report["error_reasons"] = dict(reasons)
    report["most_common_errors"] = [{"real": real, "read": read, "count": count} for (real, read), count in
                                    counts.most_common() if real != read][:15]
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    confusion_picture(counts, picture)
    for row in report["conditions"] + report["cell_size_sweep"]:
        print(row)
    print(report["error_reasons"], "smallest cell:", smallest)
    print(f"Saved {output.name} and {picture.name}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="B1: Arabic letters")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", help="Camera index, video, image or image folder (default: 0)")
    mode.add_argument("--make-sheet", type=Path, metavar="PNG", help="Create a printable test sheet")
    mode.add_argument("--experiments", action="store_true", help="Measure the reader")
    parser.add_argument("--words", type=Path, default=DEFAULT_WORDS, help="UTF-8 file, one Arabic word per line")
    parser.add_argument("--mirror", action="store_true", help="Correct a mirrored camera")
    parser.add_argument("--size", type=int, default=12, help="Rows and columns of --make-sheet (8 to 16)")
    parser.add_argument("--seed", type=int, default=1, help="Another number gives another sheet")
    parser.add_argument("--font", help="Font file for --make-sheet (default: a font of this computer)")
    args = parser.parse_args(argv)
    if not 8 <= args.size <= 16:
        parser.error("--size must be between 8 and 16")
    try:
        fonts = available_fonts()
        if args.experiments:
            run_experiments(ROOT / "B1_evaluation.json", ROOT / "B1_confusion_matrix.png")
            return 0
        words = load_arabic_words(args.words)
        if args.make_sheet:
            font = (args.font, 0) if args.font else fonts[-1]
            make_sheet(args.make_sheet, words, args.size, args.seed, font)
            return 0
        body_templates(fonts)                                   # prepare the templates before the video starts
        solver = ArabicSolver(words, args.mirror)
        value = args.source if args.source is not None else "0"
        source = int(value) if value.isascii() and value.isdecimal() else Path(value)
        if isinstance(source, Path) and source.is_file() and source.suffix.lower() in IMAGE_SUFFIXES:
            run_picture(source, solver)
        else:
            run_live(source, "gaussian", "adaptive", ROOT / "snapshots", process=solver.process,
                     render=arabic_display, window_title=WINDOW_TITLE, window_size=WINDOW_SIZE,
                     on_reset=solver.reset)
    except (OSError, ValueError, cv.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())