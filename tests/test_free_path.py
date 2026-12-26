import unittest

import numpy as np

from ar_wordsearch.Free_Path import (
    MAX_PATHS, FreePathSolver, all_neighbors, as_cells, bent_puzzle, brute_force, draw_sheet, search_free_paths,
)
from ar_wordsearch.T3_Recognition_Search import EXACT_FOUND, NOT_FOUND, UNCERTAIN_FOUND
from ar_wordsearch.T5_AR_Integration import overlay_paths

# The 9x9 grid printed in the project description: CAMERA bends, PIXEL is straight.
PDF_GRID = ("FNWNUJPGZ", "PCAFQQHZA", "ALSMCEZYH", "HWBEXYNTO", "BARPWDULA",
            "EXCDZAOFR", "XKMPEFVBP", "HCPIXELVY", "YSXCDRPRM")


def search(rows, *words):
    return search_free_paths(as_cells(rows), words, all_neighbors(len(rows), len(rows[0])))


class FreePathTests(unittest.TestCase):
    def test_example_from_the_project_description(self):
        results = search(PDF_GRID, "CAMERA", "PIXEL", "ROBOT")
        camera = [item["cells"] for item in results["CAMERA"]["exact"]]
        self.assertIn(((1, 1), (1, 2), (2, 3), (3, 3), (4, 2), (4, 1)), camera)
        self.assertIn(((7, 2), (7, 3), (7, 4), (7, 5), (7, 6)),
                      [item["cells"] for item in results["PIXEL"]["exact"]])
        self.assertEqual(results["ROBOT"]["status"], NOT_FOUND)

    def test_a_cell_is_never_used_twice(self):
        self.assertEqual(search(("ABX", "XXX", "XXX"), "ABA")["ABA"]["status"], NOT_FOUND)

    def test_all_paths_are_returned(self):
        results = search(("CAX", "ATX", "XXX"), "CAT")
        self.assertEqual({item["cells"] for item in results["CAT"]["exact"]},
                         {((0, 0), (0, 1), (1, 1)), ((0, 0), (1, 0), (1, 1))})

    def test_palindrome_is_reported_once(self):
        self.assertEqual(len(search(("LEVEL", "XXXXX"), "LEVEL")["LEVEL"]["exact"]), 1)

    def test_word_that_is_the_start_of_another_word(self):
        results = search(("EDGE", "XXXS"), "EDGE", "EDGES")
        self.assertEqual([r["status"] for r in results.values()], [EXACT_FOUND, EXACT_FOUND])

    def test_same_answer_as_brute_force(self):
        words = ("CAMERA", "PIXEL", "EDGE", "BLUR")
        for seed in range(10):
            board, _ = bent_puzzle(10, words, seed)
            results = search(board, *words)
            for word in words:
                self.assertEqual({item["cells"] for item in results[word]["exact"]}, brute_force(board, word))

    def test_one_doubtful_letter_is_allowed_but_a_confident_one_is_not(self):
        for quality, expected in (("uncertain", UNCERTAIN_FOUND), ("confident", NOT_FOUND)):
            cells = as_cells(("CQRN", "XXRE"))   # CORNE needs O, the reader said Q
            cells[0, 1] = {"letter": "Q", "quality": quality, "score": 0.80, "candidates": [
                {"letter": "Q", "score": 0.80}, {"letter": "O", "score": 0.78}]}
            result = search_free_paths(cells, ("CORNE",), all_neighbors(2, 4))["CORNE"]
            self.assertEqual(result["status"], expected)

    def test_path_limit(self):
        result = search(("AAAA",) * 4, "AAAA")["AAAA"]
        self.assertEqual(len(result["exact"]), MAX_PATHS)

    def test_live_solver_draws_and_switches_paths(self):
        words = ("CAMERA", "PIXEL", "KERNEL", "VISION")
        board, _ = bent_puzzle(10, (*words, "CAMERA"), 3)
        solver = FreePathSolver(words)
        page = draw_sheet(board, words)
        for _ in range(8):
            update = solver.process(page)
        self.assertIn("projected", update)
        np.testing.assert_array_equal(update["solution"]["matrix"], board)
        before = dict((w, p) for w, _, p in overlay_paths(update["solution"]["words"]))
        self.assertTrue(all(len(paths) == 1 for paths in before.values()))
        self.assertIn("CAMERA path 2/", solver.next_path())
        after = dict((w, p) for w, _, p in overlay_paths(solver.process(page)["solution"]["words"]))
        self.assertNotEqual(before["CAMERA"], after["CAMERA"])


if __name__ == "__main__":
    unittest.main()
