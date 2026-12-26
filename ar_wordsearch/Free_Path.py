"""B2 (bonus): find and draw words whose path may bend, as in the game "Wasla".

This file only ADDS to the project. It imports T1-T5 and changes none of them.

  1. Trie          the target words stored letter by letter, to stop wrong paths early
  2. Backtracking  step from a letter to one of its 8 neighbours, never reusing a cell
  3. Tracker       T4's tracker, but reading a sheet runs the free-path search
  4. Solver        T5's AR layer, plus start/end numbers and direction arrows
  5. Live window   same keys as T5, plus N = show the next path of a word

Run:    python -m ar_wordsearch.B2_Free_Path --source 0 --words words.txt
Image:  python -m ar_wordsearch.B2_Free_Path --source B2_sheet.png
Sheet:  python -m ar_wordsearch.B2_Free_Path --make-sheet B2_sheet.png
Tests:  python -m ar_wordsearch.B2_Free_Path --experiments
"""

import argparse
import json
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2 as cv
import numpy as np

from .T1_Video_Preprocessing import IMAGE_SUFFIXES, ROOT, TITLE, VideoSource, read_image, save_snapshot
from .T2_Grid_Detection import WHITE, build_cell_maps, homography
from .T3_Recognition_Search import (
    ALPHABET, EXACT_FOUND, NOT_FOUND, UNCERTAIN_FOUND, load_words, recognize_grid_cells,
    replacement, template_bank,
)
from .T4_Tracking import IDENTITY_CELL, TRACK, GridTracker, letters, matrix_preview, vote_cells
from .T5_AR_Integration import (
    DEFAULT_WORDS, WINDOW_SIZE, ARSolver, blend_projection, cell_centers, make_final_display, overlay_paths,
)


MAX_PATHS = 200         
MIN_TOLERANT_LENGTH = 5 
WINDOW_TITLE = f"{TITLE} | B2 Free Path"


#1. Trie
class TrieNode:

    def __init__(self):
        # الحروف الممكنه/قاموس 
        self.children = {}
        #الكلمة الي بتخلص 
        self.word = None     
        #كم كلمة لسا عم ندور عليها  
        self.active = 0       

def build_trie(words):
    root = TrieNode()
    for word in words:
        node = root
        node.active += 1
        for letter in word:
            node = node.children.setdefault(letter, TrieNode())
            node.active += 1
        node.word = word
    return root


def retire(root, word):
    """Stop looking for a word that has reached MAX_PATHS."""
    node = root
    node.active -= 1
    for letter in word:
        node = node.children[letter]
        node.active -= 1


# 2. Backtracking
#من كل كلمة منحاول نكون الكلمة وننتقل للبحث ضمن الجيران فقط وان كان في طريق مسدود منرجع خطوه 
def find_paths(cells, words, neighbor_map, alternatives=None):
#cells the word that already been read from t3
#altenatives هو بدائل الحرف الي ممكن يتم الغلط فيها "ممكن يكون قصده غير حرف "
    root = build_trie(words)
    found = {word: [] for word in words}
    seen = set()
    #path الطريق الحالي بالتريتب used نفس خلايا الطريق بس ك set للفحص السريع , changes الحروف المبدله ان وجدت 
    path, used, changes = [], set(), []

    def visit(position, parent):
        read = cells[position]["letter"]
        options = [(read, None)]
        if alternatives and not changes:
            options += alternatives.get(position, {}).items()
        for letter, change in options:
            node = parent.children.get(letter)
            if node is None or not node.active:
                continue                               
            path.append(position)
            used.add(position)
            if change is not None:
                changes.append({"cell": position, **change})

            if node.word is not None:
                record(node.word)
            if node.children:
                for neighbor in neighbor_map[position]:
                    if neighbor not in used:
                        visit(neighbor, node)

            path.pop()                                 
            used.discard(position)
            if change is not None:
                changes.pop()

    def record(word):
        cells_of_path = tuple(path)
        key = min(cells_of_path, cells_of_path[::-1]) if word == word[::-1] else cells_of_path
        if (word, key) in seen or len(found[word]) >= MAX_PATHS:
            return
        seen.add((word, key))
        found[word].append({"start": path[0], "end": path[-1], "cells": cells_of_path,
                            "substitutions": list(changes)})
        if len(found[word]) == MAX_PATHS:
            retire(root, word)

    for start in np.ndindex(cells.shape):
        visit(start, root)
    return found


def search_free_paths(cells, words, neighbor_map):

    words = tuple(dict.fromkeys(words))
    exact = find_paths(cells, words, neighbor_map)
    missing = [word for word in words if not exact[word] and len(word) >= MIN_TOLERANT_LENGTH]
    tolerant = {}
    if missing:
        alternatives = {}
        for position, cell in np.ndenumerate(cells):
            for candidate in cell.get("candidates", ()):
                letter = candidate["letter"]
                change = replacement(cell, letter) if letter != cell["letter"] else None
                if change is not None:                 # T3's rule: uncertain cell and a close score
                    alternatives.setdefault(position, {})[letter] = change
        if alternatives:
            tolerant = find_paths(cells, missing, neighbor_map, alternatives)
    results = {}
    for word in words:
        doubtful = tolerant.get(word, [])
        status = EXACT_FOUND if exact[word] else UNCERTAIN_FOUND if doubtful else NOT_FOUND
        results[word] = {"word": word, "status": status, "exact": exact[word], "tolerant": doubtful}
    return results


# 3. Tracker
def occurrences(result):
    return result["exact"] or result["tolerant"]


def select_paths(results, choice):
    """Keep only the chosen path of each word, so T5 draws one path per word."""
    view = {}
    for word, result in results.items():
        paths = occurrences(result)
        kept = [paths[choice.get(word, 0) % len(paths)]] if paths else []
        view[word] = {**result, "exact": kept if result["exact"] else [],
                      "tolerant": [] if result["exact"] else kept}
    return view


class FreePathTracker(GridTracker):
    """T4's tracker. Only the reading step differs: it searches bent paths."""

    def __init__(self, words, **settings):
        self.choice = {}
        super().__init__(words, **settings)

    def read_cells(self, frame, corners, visible, update):
        start = perf_counter()
        rows, cols, size = (self.grid[key] for key in ("rows", "cols", "cell_size"))
        forward = homography(corners, cols * size, rows * size)
        flat = cv.warpPerspective(frame, forward, (cols * size, rows * size))
        cells, _ = build_cell_maps(flat, np.linalg.inv(forward), rows, cols, size)
        grid = {**self.grid, "cell_map": cells}
        self.counts["recognitions"] += 1
        search_ms = 0
        if self.first_read is None:
            # First reading: try the four turns and keep the one where most words are found.
            readings = recognize_grid_cells(grid, range(4), visible=visible)
            search_start = perf_counter()
            ranking = []
            for turn, reading in enumerate(readings):
                results = search_free_paths(reading, self.words, grid["neighbor_map"])
                states = [result["status"] for result in results.values()]
                ranking.append((states.count(EXACT_FOUND), states.count(UNCERTAIN_FOUND),
                                float(np.mean([cell["score"] for cell in reading.flat])), -turn))
            search_ms = (perf_counter() - search_start) * 1000
            self.counts["word_search_calls"] += 4
            best = max(ranking)
            turn = -best[3]
            self.first_read = {"turn": turn, "ambiguous": best[0] == 0}
            sample = readings[turn]
        else:
            sample = recognize_grid_cells(grid, (self.first_read["turn"],), visible=visible)[0]
        self.votes.append(sample)
        update["detail"] = f"Accepted reading {len(self.votes)} of {self.vote_frames}"

        if len(self.votes) == self.vote_frames:
            stable = vote_cells(self.votes)
            search_start = perf_counter()
            results = search_free_paths(stable, self.words, grid["neighbor_map"])
            search_ms += (perf_counter() - search_start) * 1000
            self.counts["word_search_calls"] += 1
            self.counts["word_updates"] += 1
            turn = self.first_read["turn"]
            oriented = np.rot90(stable, turn)
            indices = np.rot90(np.arange(rows * cols).reshape(rows, cols), turn)
            self.solution = {
                "cells": stable, "oriented_cells": oriented, "matrix": letters(oriented),
                "orientation": turn * 90, "ambiguous": self.first_read["ambiguous"],
                "t2_indices": np.stack(np.unravel_index(indices, (rows, cols)), axis=-1),
                "all_paths": results, "words": select_paths(results, self.choice),
                "preview": matrix_preview(oriented)}
            self.votes.clear()
            self.first_read = None
            self.state = TRACK
            update["new"] = True
            update["detail"] = "Temporal vote complete"
        if search_ms:
            update["times"]["Search"] = search_ms
        update["times"]["Read"] = (perf_counter() - start) * 1000 - search_ms

    def next_path(self):
        """Show the next path of every word that has more than one. Return a status message."""
        if self.solution is None:
            return "No reading yet"
        shown = []
        for word, result in self.solution["all_paths"].items():
            total = len(occurrences(result))
            if total > 1:
                self.choice[word] = (self.choice.get(word, 0) + 1) % total
                shown.append(f"{word} path {self.choice[word] + 1}/{total}")
        self.solution["words"] = select_paths(self.solution["all_paths"], self.choice)
        return "   ".join(shown) or "Every word has a single path"


# 4. Solver
def build_marks(grid, paths, colors, orientation):
    """Draw direction arrows and start/end numbers on a premultiplied BGRA layer."""
    size = grid["cell_size"]
    layer = np.zeros((grid["rows"] * size, grid["cols"] * size, 4), np.uint8)

    def stamp(mask, left, top, color):
        """Paint `color` through a small mask whose top-left corner is (left, top)."""
        h, w = mask.shape
        area = layer[top:top+h, left:left+w]
        weight = mask[:area.shape[0], :area.shape[1], None].astype(np.float32) / 255
        area[:] = np.uint8(np.rint(area * (1 - weight) + np.float32((*color, 255)) * weight))

    def badge(center, number, corner, color):
        """A numbered disc, turned so that it is upright when the letters are upright."""
        side = max(11, round(size * 0.40)) | 1
        disc = np.zeros((side, side), np.uint8)
        cv.circle(disc, (side // 2, side // 2), side // 2, 255, cv.FILLED, cv.LINE_AA)
        text = np.zeros((side * 4, side * 4), np.uint8)
        value = str(number)
        scale = side * 4 / (34 if len(value) == 1 else 46)
        (w, h), _ = cv.getTextSize(value, cv.FONT_HERSHEY_SIMPLEX, scale, 1)
        cv.putText(text, value, ((side*4 - w) // 2, (side*4 + h) // 2), cv.FONT_HERSHEY_SIMPLEX,
                   scale, 255, max(2, side // 3), cv.LINE_AA)
        text = np.rot90(cv.resize(text, (side, side), interpolation=cv.INTER_AREA), -(orientation // 90))
        # Different words use different corners of the cell, so shared cells stay readable.
        shift = size * 0.30 * np.float32(((-1, -1), (1, -1), (1, 1), (-1, 1))[corner % 4])
        left, top = np.int32(np.rint(center + shift - side / 2))
        left, top = np.clip((left, top), 0, (layer.shape[1] - side, layer.shape[0] - side))
        stamp(disc, left, top, color)
        stamp(text, left, top, WHITE)

    for index, (word, _, chosen) in enumerate(paths):
        dark = tuple(int(level * 0.45) for level in colors[word])
        for path in chosen:
            centers = cell_centers(path, size)
            for a, b in zip(centers[:-1], centers[1:]):
                along = (b - a) / np.linalg.norm(b - a)
                across = np.float32((-along[1], along[0]))
                middle, r = (a + b) / 2, size * 0.13
                corner = np.int32(np.floor(middle - size * 0.25))
                triangle = np.float32((middle + along*r, middle - along*r + across*r,
                                       middle - along*r - across*r)) - corner
                mask = np.zeros((size // 2 + 1, size // 2 + 1), np.uint8)
                cv.fillConvexPoly(mask, np.int32(np.rint(triangle)), 255, cv.LINE_AA)
                stamp(mask, *corner, dark)
            badge(centers[0], 1, index, dark)
            if len(path) > 1:
                badge(centers[-1], len(path), index, dark)
    return layer


class FreePathSolver(ARSolver):
    """T5's solver. T5 already draws a line through ANY list of cells, so bends come for free."""

    def __init__(self, words, mirror=False):
        super().__init__(words, mirror)
        self.tracker = FreePathTracker(words)
        self.marks = self.marks_key = None

    def next_path(self):
        return self.tracker.next_path()

    def process(self, original, filter_method="gaussian", threshold_method="adaptive"):
        update = super().process(original, filter_method, threshold_method)
        if "projected" not in update:
            return update
        start = perf_counter()
        grid, solution = update["grid"], update["solution"]
        key = self.overlay_key, solution["orientation"]
        if key != self.marks_key:
            self.marks = build_marks(grid, overlay_paths(solution["words"]), self.colors,
                                     solution["orientation"])
            self.marks_key = key
        # Same projection and same hand mask as T5, for the numbers and arrows.
        surface = homography(self.tracker.raw_corners, grid["cols"] * IDENTITY_CELL,
                             grid["rows"] * IDENTITY_CELL)
        update["projected"], _ = blend_projection(update["projected"], self.marks, grid,
                                                  update["blocked"], np.linalg.inv(surface))
        update["times"]["Marks"] = (perf_counter() - start) * 1000
        return update


#5. Live window
class StillImage:
    """One picture shown again and again, to try B2 without a camera."""

    kind, fps = "images", 0.0

    def __init__(self, path):
        self.frame = read_image(path)
        if self.frame is None:
            raise ValueError(f"Cannot decode {path}")

    def read(self):
        return self.frame

    def release(self):
        pass


def run_window(source_arg, solver, snapshot_dir):
    """T1's run_live has no hook for a new key, so B2 uses this small loop of its own."""
    still = isinstance(source_arg, Path) and source_arg.is_file() and source_arg.suffix.lower() in IMAGE_SUFFIXES
    source = StillImage(source_arg) if still else VideoSource(source_arg)
    interval = 1 / source.fps if source.fps else 0
    update, fps, previous, message = None, None, None, "N  Next path"
    paused = debug = False
    samples, failures, next_time = [], 0, 0.0
    status = {"camera": "Live camera", "video": "Playing video", "images": "Images"}[source.kind]
    try:
        cv.namedWindow(WINDOW_TITLE, cv.WINDOW_NORMAL | cv.WINDOW_KEEPRATIO)
        cv.resizeWindow(WINDOW_TITLE, *WINDOW_SIZE)
        while True:
            now = perf_counter()
            if not paused and now >= next_time:
                try:
                    frame = source.read()
                    failures = 0
                except OSError:
                    failures += 1
                    if source.kind != "camera" or failures >= 3:
                        raise
                    continue
                if frame is None:
                    if update is None:
                        raise OSError("The source produced no readable frames.")
                    break
                else:
                    update = solver.process(frame)
                    if previous is not None:
                        fps = 1 / (now - previous)
                        samples.append(fps)
                    previous = now
                    next_time = max(now, (next_time or now) + interval)
            cv.imshow(WINDOW_TITLE, make_final_display(update, fps, "Paused" if paused else status,
                                                       debug, message))
            wait = 30 if paused else min(30, max(1, round((next_time - perf_counter()) * 1000)))
            key = chr(cv.waitKey(wait) & 0xFF).lower()
            if key == "q" or cv.getWindowProperty(WINDOW_TITLE, cv.WND_PROP_VISIBLE) < 1:
                break
            if key == "p":
                paused, previous, fps = not paused, None, None
            elif key == "d":
                debug = not debug
            elif key == "n":
                message = solver.next_path()
                if paused and update is not None:
                    update = solver.process(update["original"])     # redraw the frozen frame
            elif key == "r" and update is not None:
                update = solver.reset(update)
                solver.tracker.choice.clear()
                message = "Puzzle reset"
            elif key == "s" and update is not None:
                message = f"Saved original: {save_snapshot(update['original'], snapshot_dir).name}"
    finally:
        source.release()
        cv.destroyAllWindows()
        if samples:
            print(f"Median display FPS: {median(samples):.2f}")


# Test sheet and experiments
def as_cells(rows):
    """Turn known letters into the cell records the search expects."""
    return np.array([[{"letter": letter, "quality": "confident"} for letter in row] for row in rows])


def all_neighbors(rows, cols):
    return {(r, c): [(y, x) for y in range(max(0, r-1), min(rows, r+2))
                     for x in range(max(0, c-1), min(cols, c+2)) if (y, x) != (r, c)]
            for r in range(rows) for c in range(cols)}


def bent_puzzle(size, words, seed):
    """Hide every word on a random path that bends, then fill the rest with random letters."""
    rng = np.random.default_rng(seed)
    board = np.full((size, size), "")
    neighbors = all_neighbors(size, size)
    placed = []
    for word in words:
        for _ in range(3000):
            path = [tuple(map(int, rng.integers(0, size, 2)))]
            while len(path) < len(word):
                free = [cell for cell in neighbors[path[-1]] if cell not in path]
                if not free:
                    break
                path.append(free[rng.integers(len(free))])
            steps = {(b[0]-a[0], b[1]-a[1]) for a, b in zip(path, path[1:])}
            if (len(path) == len(word) and len(steps) > 1
                    and all(board[cell] in ("", letter) for cell, letter in zip(path, word))):
                for cell, letter in zip(path, word):
                    board[cell] = letter
                placed.append((word, tuple(path)))
                break
        else:
            raise ValueError(f"Could not place {word} on a {size}x{size} grid.")
    for position in np.ndindex(board.shape):
        if board[position] == "":
            board[position] = ALPHABET[rng.integers(26)]
    return board, placed


def draw_sheet(board, words):
    """Draw a portrait page: title, framed letters, word list."""
    rows, cols = board.shape
    page = np.full((1754, 1240, 3), 255, np.uint8)
    step = 1040 // cols
    left, top = (1240 - cols * step) // 2, 230

    def text(value, x, y, scale, stroke, centered=False):
        (w, h), _ = cv.getTextSize(value, cv.FONT_HERSHEY_DUPLEX, scale, stroke)
        at = (x - w // 2, y + h // 2) if centered else (x, y)
        cv.putText(page, value, at, cv.FONT_HERSHEY_DUPLEX, scale, (25, 25, 25), stroke, cv.LINE_AA)

    text("FREE-PATH WORD SEARCH", 620, 130, 1.9, 4, True)
    cv.rectangle(page, (left, top), (left + cols * step, top + rows * step), (15, 15, 15), 7)
    for (row, col), letter in np.ndenumerate(board):
        text(letter, left + col * step + step // 2, top + row * step + step // 2, step / 52, max(2, step // 22), True)
    for i, word in enumerate(dict.fromkeys(words)):
        text(word, 130 + (i % 3) * 350, 1390 + (i // 3) * 70, 1.2, 2)
    return page


def make_sheet(output, words, size, seed):
    """Every word but the last is hidden. The first is hidden twice, to try the N key."""
    hidden = [*words[:-1], words[0]] if len(words) > 1 else list(words)
    board, placed = bent_puzzle(size, hidden, seed)
    success, data = cv.imencode(".png", draw_sheet(board, words))
    if not success:
        raise OSError("Could not encode the sheet.")
    output.write_bytes(data.tobytes())
    output.with_suffix(".json").write_text(json.dumps(
        {"rows": ["".join(row) for row in board], "hidden": placed}, indent=1), encoding="utf-8")
    print(f"Saved {output} and its solution {output.with_suffix('.json').name}")


def brute_force(rows, word):
    """Slow reference without a Trie, used only to check the search."""
    neighbors = all_neighbors(len(rows), len(rows[0]))
    paths = [(cell,) for cell in neighbors if rows[cell[0]][cell[1]] == word[0]]
    for letter in word[1:]:
        paths = [path + (cell,) for path in paths for cell in neighbors[path[-1]]
                 if cell not in path and rows[cell[0]][cell[1]] == letter]
    return set(paths)


def run_experiments(output):
    report = {"search_16x16_ten_words": {}, "end_to_end": []}
    ten = ("CAMERA", "PIXEL", "KERNEL", "FILTER", "CORNER", "VISION", "MATRIX", "EDGE", "TRACKER", "BLUR")
    times, correct, hidden_found, total = [], 0, 0, 0
    neighbors = all_neighbors(16, 16)
    for seed in range(100):
        board, placed = bent_puzzle(16, ten, seed)
        cells = as_cells(board)
        start = perf_counter()
        results = search_free_paths(cells, ten, neighbors)
        times.append((perf_counter() - start) * 1000)
        correct += all({item["cells"] for item in results[word]["exact"]} == brute_force(board, word)
                       for word in ten)
        for word, path in placed:
            total += 1
            hidden_found += any(item["cells"] == path for item in results[word]["exact"])
    report["search_16x16_ten_words"] = {
        "boards": len(times), "boards_equal_to_brute_force": correct,
        "hidden_paths_found": hidden_found, "hidden_paths": total,
        "median_ms": round(median(times), 3), "max_ms": round(max(times), 3), "frame_ms_at_15_fps": 66.7}

    for size in (8, 12, 16):
        words = ten if size > 8 else ten[:5]                   # ten words do not fit on 8x8
        board, _ = bent_puzzle(size, words, 100 + size)
        for turn in range(4):
            page = np.ascontiguousarray(np.rot90(draw_sheet(board, words), turn))
            solver = FreePathSolver(words)
            stages = []
            for _ in range(25):
                update = solver.process(page)
                stages.append(update["times"])
            solution = update["solution"]
            entry = {"grid": size, "page_turn_ccw": turn * 90, "state": update["state"]}
            if solution is not None:
                entry.update(
                    letter_accuracy=round(float((solution["matrix"] == board).mean()), 4)
                    if solution["matrix"].shape == board.shape else 0.0,
                    exact=sum(r["status"] == EXACT_FOUND for r in solution["words"].values()),
                    uncertain=sum(r["status"] == UNCERTAIN_FOUND for r in solution["words"].values()),
                    words=len(words), projected="projected" in update,
                    marks_ms=round(median(s["Marks"] for s in stages if "Marks" in s), 2))
            report["end_to_end"].append(entry)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="B2: words whose path may bend")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--source", help="Camera index, video, image or image folder (default: 0)")
    mode.add_argument("--make-sheet", type=Path, metavar="PNG", help="Create a printable test sheet")
    mode.add_argument("--experiments", action="store_true", help="Measure speed and correctness")
    parser.add_argument("--words", type=Path, default=DEFAULT_WORDS, help="One English word per line")
    parser.add_argument("--mirror", action="store_true", help="Correct a mirrored camera")
    parser.add_argument("--size", type=int, default=12, help="Rows and columns of --make-sheet (8 to 16)")
    parser.add_argument("--seed", type=int, default=1, help="Another number gives another sheet")
    args = parser.parse_args(argv)
    if not 8 <= args.size <= 16:
        parser.error("--size must be between 8 and 16")
    try:
        fallback = args.words == Path("words.txt") and not args.words.exists()
        words = load_words(DEFAULT_WORDS if fallback else args.words)
        if args.make_sheet:
            make_sheet(args.make_sheet, words, args.size, args.seed)
            return 0
        template_bank()
        if args.experiments:
            run_experiments(ROOT / "B2_evaluation.json")
        else:
            value = args.source if args.source is not None else "0"
            source = int(value) if value.isascii() and value.isdecimal() else Path(value)
            run_window(source, FreePathSolver(words, args.mirror), ROOT / "snapshots")
    except (OSError, ValueError, cv.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())