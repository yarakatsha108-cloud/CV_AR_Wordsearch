import unittest
from unittest.mock import patch

import numpy as np

from ar_wordsearch.T2_Grid_Detection import homography
from ar_wordsearch.T3_Recognition_Search import EXACT_FOUND, NOT_FOUND, UNCERTAIN_FOUND, search_words
from ar_wordsearch.T4_Tracking import LOST, SEARCH, TRACK, project
from ar_wordsearch.T5_AR_Integration import (
    ARSolver, blend_projection, build_overlay, cell_centers, overlay_paths, word_colors,
)


def result(status, *paths):
    return {"status": status,
            "exact": [{"cells": path} for path in paths] if status == EXACT_FOUND else [],
            "tolerant": [{"cells": path} for path in paths] if status == UNCERTAIN_FOUND else []}


def test_grid():
    corners = np.float32(((0, 0), (119, 0), (119, 79), (0, 79)))
    forward = homography(corners, 120, 80)
    return {"rows": 4, "cols": 6, "cell_size": 20, "corners": corners,
            "forward_homography": forward, "inverse_homography": np.linalg.inv(forward)}


class ARIntegrationTests(unittest.TestCase):
    def test_word_search_in_eight_directions_and_reverse(self):
        letters = np.full((5, 5), "X")
        letters[2, 2] = "A"
        for dy, dx in ((y, x) for y in (-1, 0, 1) for x in (-1, 0, 1) if y or x):
            letters[2 + dy, 2 + dx] = "B"
            letters[2 + 2 * dy, 2 + 2 * dx] = "C"
        cells = np.array([[{"letter": letter, "quality": "confident"} for letter in row] for row in letters])
        words = search_words(cells, ("ABC", "CBA", "ROBOT"))
        forward = {item["cells"] for item in words["ABC"]["exact"]}
        self.assertEqual(len(forward), 8)
        self.assertEqual({item["cells"] for item in words["CBA"]["exact"]}, {p[::-1] for p in forward})
        self.assertEqual(words["ROBOT"]["status"], NOT_FOUND)

    def test_rectangular_centers_and_inverse_projection(self):
        centers = cell_centers(((3, 5), (0, 0), (2, 1)), 20)
        np.testing.assert_array_equal(centers, ((109.5, 69.5), (9.5, 9.5), (29.5, 49.5)))
        corners = np.float32(((104, 20), (89, 190), (11, 176), (28, 17)))
        forward = homography(corners, 120, 80)
        camera = project(centers, np.linalg.inv(forward))
        np.testing.assert_allclose(project(camera, forward), centers, atol=1e-4)

    def test_overlay_occurrences_uncertainty_and_overlap(self):
        words = {"TOP": result(EXACT_FOUND, ((0, 0), (0, 1), (0, 2)), ((3, 5), (3, 4), (3, 3))),
                 "DIAGONAL": result(EXACT_FOUND, ((2, 3), (1, 2), (0, 1))),
                 "MAYBE": result(UNCERTAIN_FOUND, ((2, 5), (1, 5))),
                 "MISSING": result(NOT_FOUND)}
        colors = word_colors(words)
        self.assertEqual(colors, word_colors(words))
        self.assertEqual(len(set(colors.values())), len(words))
        layer = build_overlay(test_grid(), overlay_paths(words), colors)
        self.assertEqual(layer.shape, (80, 120, 4))
        self.assertGreater(layer[10, 30, 3], layer[10, 10, 3])
        self.assertGreater(layer[70, 90, 3], layer[30, 110, 3])
        self.assertGreater(layer[30, 110, 3], 0)
        self.assertEqual(layer[70, 10, 3], 0)

    def test_premultiplied_blending_and_occlusion(self):
        frame = np.full((80, 120, 3), 100, np.uint8)
        overlay = np.zeros((80, 120, 4), np.uint8)
        overlay[10:20, 10:30] = (100, 25, 50, 128)
        blocked = np.zeros((80, 120), np.uint8)
        blocked[:, :20] = 255
        blended, (_, _, alpha) = blend_projection(frame, overlay, test_grid(), blocked, np.eye(3))
        np.testing.assert_array_equal(blended[15, 25], (150, 75, 100))
        np.testing.assert_array_equal(blended[15, 15], (100, 100, 100))
        self.assertEqual(alpha[15, 15], 0)
        np.testing.assert_array_equal(blended[0, 0], frame[0, 0])
        np.testing.assert_array_equal(frame, np.full_like(frame, 100))

    def test_cache_visibility_gate_loss_and_reset(self):
        solver = ARSolver(("AB",))
        grid = test_grid()
        frame = np.full((80, 120, 3), 230, np.uint8)
        solution = {"words": {"AB": result(EXACT_FOUND, ((1, 1), (1, 2)))}}
        solver.tracker.raw_corners = grid["corners"]

        def update(visible=None, state=TRACK, pose=grid, reading=solution):
            return {"grid": pose, "solution": reading, "visible": visible, "state": state, "times": {}}

        visible = np.ones((4, 6), bool)
        changed = {"words": {"AB": result(UNCERTAIN_FOUND, ((1, 1), (1, 2)))}}
        frames = [update(visible), update(visible), update(), update(visible, reading=None),
                  update(visible, reading=changed), update(state=LOST, pose=None, reading=None)]
        with patch.object(solver.tracker, "process", side_effect=frames):
            first, same, blur, suspect, different, lost = [solver.process(frame) for _ in frames]
        self.assertIs(first["overlay"], same["overlay"])
        self.assertNotIn("projected", blur)
        self.assertNotIn("overlay", suspect)
        self.assertIsNot(first["overlay"], different["overlay"])
        self.assertNotIn("projected", lost)
        self.assertEqual(solver.counts, {"overlay_rebuilds": 2, "projection_calls": 3})
        self.assertIsNone(solver.reference)
        solver.tracker.votes.append(object())
        reset = solver.reset(first)
        self.assertEqual(reset["state"], SEARCH)
        self.assertFalse(solver.tracker.votes)
        self.assertIsNone(solver.overlay)
        self.assertIsNone(reset["solution"])
        self.assertNotIn("projected", reset)


if __name__ == "__main__":
    unittest.main()
