"""T6: compare From_Scratch.py (NumPy) with OpenCV on the pictures of our project.

python -m ar_wordsearch.Compare_Scratch
Saves T6_evaluation.json and T6_comparison.png
"""

import json
from time import perf_counter

import cv2 as cv
import numpy as np

from . import From_Scratch as S
from .T1_Video_Preprocessing import ROOT, read_image
from .T2_Grid_Detection import build_cell_maps, process_grid_frame
from .T3_Recognition_Search import recognize_grid_cells

PICTURES = ("example_1.png", "example_2.jpg")
KERNELS = {"square 3x3": np.ones((3, 3), np.uint8), "ellipse 9x9": cv.getStructuringElement(cv.MORPH_ELLIPSE, (9, 9))}


def timed(function, *args, **kwargs):
    start = perf_counter()
    result = function(*args, **kwargs)
    return result, (perf_counter() - start) * 1000


def camera_view(picture):
    """A tilted view of the page. We choose the matrix, so we know the right answer."""
    height, width = picture.shape[:2]
    page = np.float32([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])
    seen = page * 0.8 + np.float32([(0.10 * width, 0.05 * height), (0.02 * width, 0.12 * height),
                                    (0.12 * width, 0.02 * height), (0.05 * width, 0.09 * height)])
    truth = cv.getPerspectiveTransform(page, seen)
    return cv.warpPerspective(picture, truth, (width, height), borderValue=(90, 90, 90)), truth, page


def orb_matches(first, second):
    """ORB matches with the ratio test of T4 (0.78). Some of them are still wrong."""
    orb = cv.ORB_create(1000)
    points, descriptors = orb.detectAndCompute(first, None)
    points_2, descriptors_2 = orb.detectAndCompute(second, None)
    pairs = cv.BFMatcher(cv.NORM_HAMMING).knnMatch(descriptors, descriptors_2, k=2)
    matches = [pair[0] for pair in pairs if len(pair) == 2 and pair[0].distance < 0.78 * pair[1].distance]
    return (np.float32([points[m.queryIdx].pt for m in matches]),
            np.float32([points_2[m.trainIdx].pt for m in matches]))


def main():
    rows = []
    S.find_homography([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 0), (2, 0), (2, 2), (0, 2)])   # start NumPy before timing

    def add(picture, name, value, allowed, unit, ours=0.0, opencv=0.0):
        rows.append({"picture": picture, "test": name, "difference": round(float(value), 6), "allowed": allowed,
                     "unit": unit, "passed": bool(value <= allowed),
                     "scratch_ms": round(ours, 2), "opencv_ms": round(opencv, 2)})

    panels = []
    for name in PICTURES:
        picture = read_image(ROOT / "Examples" / name)
        processed = process_grid_frame(picture)
        grid = processed["grid"]
        gray = cv.cvtColor(picture, cv.COLOR_BGR2GRAY)
        width, height = grid["cols"] * grid["cell_size"], grid["rows"] * grid["cell_size"]
        target = np.float32([(0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)])

        # 1. Homography from the 4 corners of T2
        matrix, ours = timed(S.find_homography, grid["corners"], target)
        reference, opencv = timed(cv.getPerspectiveTransform, grid["corners"], target)
        inside = np.random.default_rng(0).uniform(grid["corners"].min(0), grid["corners"].max(0), (500, 2))
        distance = np.linalg.norm(S.project(inside, matrix) - S.project(inside, reference), axis=1).max()
        add(name, "DLT, largest distance between the two", distance, 0.01, "px", ours, opencv)

        # RANSAC on ORB matches between the page and a tilted view of it
        view, truth, page = camera_view(picture)
        source, seen = orb_matches(gray, cv.cvtColor(view, cv.COLOR_BGR2GRAY))
        (robust, inliers), ours = timed(S.find_homography_ransac, source, seen)
        (reference, mask), opencv = timed(cv.findHomography, source, seen, cv.RANSAC, 2.5, maxIters=1000)

        def corner_error(candidate):
            return np.linalg.norm(S.project(page, candidate) - S.project(page, truth), axis=1).max()

        print(f"{name}: {len(source)} matches | inliers: scratch {inliers.sum()}, OpenCV {int(mask.sum())} | "
              f"corner error in px: scratch {corner_error(robust):.2f}, OpenCV {corner_error(reference):.2f}, "
              f"DLT without RANSAC {corner_error(S.find_homography(source, seen)):.0f}")
        add(name, "RANSAC, extra error next to OpenCV", max(0, corner_error(robust) - corner_error(reference)), 0.5,
            "px", ours, opencv)

        # 2. Warping
        warped, ours = timed(S.warp, picture, matrix, (width, height))
        reference, opencv = timed(cv.warpPerspective, picture, matrix, (width, height))
        difference = cv.absdiff(warped, reference)
        add(name, "Warping, mean difference", difference.mean(), 0.5, "gray levels", ours, opencv)
        add(name, "Warping, largest difference", difference.max(), 5, "gray levels", ours, opencv)
        # The real question: does T3 read the same letters from our warped picture?
        cells, _ = build_cell_maps(warped, np.linalg.inv(matrix), grid["rows"], grid["cols"], grid["cell_size"])
        mine = recognize_grid_cells({**grid, "cell_map": cells}, (0,))[0]
        theirs = recognize_grid_cells(grid, (0,))[0]
        changed = sum(a["letter"] != b["letter"] for a, b in zip(mine.flat, theirs.flat))
        add(name, "Letters that T3 reads differently", changed, 0, "letters")

        # 3. NCC: look for one letter in the straightened grid
        flat = cv.cvtColor(reference, cv.COLOR_BGR2GRAY)
        size = grid["cell_size"]
        letter = flat[2 * size:3 * size, 3 * size:4 * size]
        scores, ours = timed(S.match_template, flat, letter)
        reference_scores, opencv = timed(cv.matchTemplate, flat, letter, cv.TM_CCOEFF_NORMED)
        add(name, "NCC, largest difference", np.abs(scores - reference_scores).max(), 0.001, "score", ours, opencv)

        # 4. Morphology and components on the mask of T1
        ink = processed["thresholded"]
        for kernel_name, kernel in KERNELS.items():
            for operation, function, code in (("Erosion", S.erode, cv.MORPH_ERODE), ("Dilation", S.dilate, cv.MORPH_DILATE),
                                              ("Opening", S.opening, cv.MORPH_OPEN), ("Closing", S.closing, cv.MORPH_CLOSE)):
                result, ours = timed(function, ink, kernel)
                reference, opencv = timed(cv.morphologyEx, ink, code, kernel)
                add(name, f"{operation}, {kernel_name}", (result != reference).sum(), 0, "pixels", ours, opencv)
        for connectivity in (4, 8):
            (count, labels, areas), ours = timed(S.connected_components, ink, connectivity)
            (count_2, labels_2), opencv = timed(cv.connectedComponents, ink, connectivity=connectivity)
            # The numbers may be in another order, so compare the shapes: one label must match one label.
            pairs = len(np.unique(labels.astype(np.int64) * count_2 + labels_2))
            add(name, f"Components, {connectivity} neighbours", abs(count - count_2) + abs(pairs - count), 0,
                "components", ours, opencv)

        side = 420
        panel = [cv.resize(warped, (side, side), interpolation=cv.INTER_AREA),
                 cv.resize(cv.warpPerspective(picture, matrix, (width, height)), (side, side), interpolation=cv.INTER_AREA),
                 cv.resize(cv.convertScaleAbs(difference, alpha=50), (side, side), interpolation=cv.INTER_AREA)]
        for image, title in zip(panel, ("NumPy warp", "OpenCV warp", "Difference x50")):
            cv.rectangle(image, (0, 0), (side, 34), (40, 30, 20), cv.FILLED)
            cv.putText(image, title, (10, 25), cv.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv.LINE_AA)
        panels.append(np.hstack(panel))

        # Theory: the same letter in a shadow (half the light), next to a different letter in good light
        shadow = np.uint8(np.rint(0.5 * letter))
        # From the same row, take the most similar cell that holds another letter: the hardest case for NCC.
        name_1 = theirs[2, 3]["letter"]
        others = {theirs[2, col]["letter"]: flat[2 * size:3 * size, col * size:(col + 1) * size]
                  for col in range(grid["cols"]) if theirs[2, col]["letter"] not in (name_1, "?")}
        name_2 = max(others, key=lambda key: S.ncc(letter, others[key]))
        other = others[name_2]
        print(f"{name}: {name_1} and {name_1} in a shadow: SSD {S.ssd(letter, shadow):,.0f}  NCC {S.ncc(letter, shadow):.3f}   |   "
              f"{name_1} and {name_2}: SSD {S.ssd(letter, other):,.0f}  NCC {S.ncc(letter, other):.3f}")

    print(f"\n{'picture':<15}{'test':<40}{'difference':>12}{'allowed':>9}  {'unit':<12}{'':<6}{'NumPy ms':>10}{'OpenCV ms':>11}")
    for row in rows:
        print(f"{row['picture']:<15}{row['test']:<40}{row['difference']:>12.4f}{row['allowed']:>9}  {row['unit']:<12}"
              f"{'OK' if row['passed'] else 'FAIL':<6}{row['scratch_ms']:>10.1f}{row['opencv_ms']:>11.2f}")
    print(f"\n{sum(row['passed'] for row in rows)} of {len(rows)} passed")
    (ROOT / "T6_evaluation.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
    success, data = cv.imencode(".png", np.vstack(panels))
    if success:
        (ROOT / "T6_comparison.png").write_bytes(data.tobytes())
    print("Saved T6_evaluation.json and T6_comparison.png")


if __name__ == "__main__":
    main()