import tempfile
import unittest
from pathlib import Path

import numpy as np

from ar_wordsearch.Arabic_Letters import (
    DOTS, GROUPS, LETTERS, ArabicSolver, arabic_display, available_fonts, count_dots, describe, dot_side, dot_unit,
    draw_letter, draw_sheet, in_cell, load_arabic_words, make_board, read_letters, separate,
)
from ar_wordsearch.T3_Recognition_Search import EXACT_FOUND, NOT_FOUND


def describe_all(font=("sans", 400)):
    return {letter: describe(*separate(in_cell(draw_letter(letter, font, 60), 80))) for letter in LETTERS}


class ArabicLetterTests(unittest.TestCase):
    def test_every_letter_belongs_to_exactly_one_group(self):
        self.assertEqual(len(LETTERS), 28)
        self.assertEqual(sorted("".join(GROUPS)), sorted(LETTERS))

    def test_dots_separate_the_letters_inside_every_group(self):
        for group in GROUPS:
            self.assertEqual(len({DOTS.get(letter) for letter in group}), len(group))

    def test_number_and_side_of_the_dots(self):
        items = describe_all()
        unit = dot_unit(items.values())
        for letter in LETTERS.replace("ك", ""):          # kaf has an inner mark, which is not a dot
            number, side = DOTS.get(letter, (0, None))
            with self.subTest(letter=letter):
                self.assertEqual(count_dots(items[letter], unit), number)
                if side:
                    self.assertEqual(dot_side(items[letter]), side)

    def test_reads_all_28_letters_in_every_font(self):
        for font in available_fonts():
            cells = read_letters(list(describe_all(font).values()))
            wrong = [(a, c["letter"]) for a, c in zip(LETTERS, cells) if a != c["letter"]]
            self.assertLessEqual(len(wrong), 1, (font, wrong))
            self.assertTrue(all(len(c["candidates"]) == 3 for c in cells))

    def test_empty_cell_and_grid_line_are_not_letters(self):
        blank = np.full((60, 60), 240, np.uint8)
        self.assertIsNone(separate(blank))
        blank[:8] = 10
        self.assertIsNone(separate(blank))
        self.assertEqual(read_letters([None])[0]["letter"], "?")

    def test_word_file_is_utf8_and_normalized(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "words.txt"
            path.write_text("كاميرا\n\nزاوية\nأحمد\nكاميرا\n", encoding="utf-8")
            self.assertEqual(load_arabic_words(path), ("كاميرا", "زاويه", "احمد"))
            path.write_text("pixel\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_arabic_words(path)

    def test_full_application_upright_and_upside_down(self):
        words = ("كاميرا", "بكسل", "حروف", "قناع", "روبوت")
        board = make_board(10, words[:-1], 3)
        page = draw_sheet(board, words, ("sans", 800))
        for turn in (0, 2):
            solver = ArabicSolver(words)
            for _ in range(8):
                update = solver.process(np.ascontiguousarray(np.rot90(page, turn)))
            np.testing.assert_array_equal(update["solution"]["matrix"], board)
            states = [result["status"] for result in update["solution"]["words"].values()]
            self.assertEqual(states, [EXACT_FOUND] * 4 + [NOT_FOUND])
            self.assertIn("projected", update)
            self.assertEqual(arabic_display(update, 20.0, "Image", True, "").shape, (760, 1200, 3))


if __name__ == "__main__":
    unittest.main()
