import re
import unittest
from pathlib import Path

import cv2 as cv
import numpy as np

from ar_wordsearch import From_Scratch as S

TRUTH = np.array([[0.9, 0.12, 30], [-0.08, 1.05, 12], [2e-4, 1e-4, 1]])


class FromScratchTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(3)

    def test_the_module_does_not_use_opencv(self):
        code = Path(S.__file__).read_text(encoding="utf-8")
        self.assertIsNone(re.search(r"import cv2|\bcv\.", code))

    def test_dlt_recovers_a_known_homography(self):
        points = self.rng.uniform(0, 500, (12, 2))
        np.testing.assert_allclose(S.find_homography(points, S.project(points, TRUTH)), TRUTH, atol=1e-8)
        with self.assertRaises(ValueError):
            S.find_homography(points[:3], points[:3])

    def test_ransac_ignores_wrong_matches(self):
        source = self.rng.uniform(0, 500, (100, 2))
        target = S.project(source, TRUTH) + self.rng.normal(0, 0.3, (100, 2))
        target[:40] = self.rng.uniform(0, 500, (40, 2))                     # 40% of the matches are wrong
        corners = np.array([(0, 0), (500, 0), (500, 500), (0, 500)])
        for seed in range(5):
            matrix, inliers = S.find_homography_ransac(source, target, seed=seed)
            error = np.linalg.norm(S.project(corners, matrix) - S.project(corners, TRUTH), axis=1).max()
            self.assertLess(error, 1.0)
            self.assertGreaterEqual(inliers[40:].sum(), 58)
        plain = S.find_homography(source, target)
        self.assertGreater(np.linalg.norm(S.project(corners, plain) - S.project(corners, TRUTH), axis=1).max(), 20)

    def test_bilinear_is_the_weighted_mean_of_four_pixels(self):
        image = np.array([[0, 100], [200, 40]], np.uint8)
        x, y = np.array([[0.5, 0.25, 1.0]]), np.array([[0.5, 0.0, 1.0]])
        np.testing.assert_allclose(S.bilinear(image, x, y), [[85, 25, 40]])

    def test_warp_matches_opencv_in_gray_and_color(self):
        for shape in ((120, 160), (120, 160, 3)):
            image = cv.GaussianBlur(self.rng.integers(0, 256, shape, np.uint8), (0, 0), 2)
            difference = cv.absdiff(S.warp(image, TRUTH, (200, 150)), cv.warpPerspective(image, TRUTH, (200, 150)))
            self.assertLessEqual(difference.max(), 5)
            self.assertLess(difference.mean(), 0.5)

    def test_ncc_matches_opencv_and_ignores_light(self):
        image = self.rng.integers(0, 256, (60, 80), np.uint8)
        template = image[20:32, 30:45]
        scores = S.match_template(image, template)
        np.testing.assert_allclose(scores, cv.matchTemplate(image, template, cv.TM_CCOEFF_NORMED), atol=1e-3)
        self.assertEqual(np.unravel_index(scores.argmax(), scores.shape), (20, 30))
        self.assertAlmostEqual(S.ncc(template, 0.5 * template + 40), 1.0, places=9)
        self.assertGreater(S.ssd(template, 0.5 * template + 40), 0)
        self.assertEqual(S.ncc(np.full((5, 5), 9), np.full((5, 5), 9)), 0.0)

    def test_morphology_matches_opencv(self):
        for image in (np.uint8(self.rng.random((50, 70)) < 0.5) * 255, self.rng.integers(0, 256, (50, 70), np.uint8)):
            for kernel in (np.ones((3, 3), np.uint8), np.ones((3, 5), np.uint8), cv.getStructuringElement(cv.MORPH_CROSS, (5, 5))):
                for function, code in ((S.erode, cv.MORPH_ERODE), (S.dilate, cv.MORPH_DILATE),
                                       (S.opening, cv.MORPH_OPEN), (S.closing, cv.MORPH_CLOSE)):
                    np.testing.assert_array_equal(function(image, kernel), cv.morphologyEx(image, code, kernel))

    def test_components(self):
        diagonal = np.eye(4, dtype=np.uint8)
        self.assertEqual(S.connected_components(diagonal, 8)[0], 2)         # background + one diagonal line
        self.assertEqual(S.connected_components(diagonal, 4)[0], 5)         # background + four points
        self.assertEqual(S.connected_components(np.zeros((5, 5), np.uint8))[0], 1)
        for density in (0.3, 0.5, 0.7):
            mask = np.uint8(self.rng.random((60, 60)) < density)
            for connectivity in (4, 8):
                count, labels, areas = S.connected_components(mask, connectivity)
                count_2, labels_2 = cv.connectedComponents(mask, connectivity=connectivity)
                self.assertEqual(count, count_2)
                self.assertEqual(len(np.unique(labels * count_2 + labels_2)), count)
                self.assertEqual(areas.sum(), mask.size)
                self.assertEqual(areas[0], (mask == 0).sum())


if __name__ == "__main__":
    unittest.main()
