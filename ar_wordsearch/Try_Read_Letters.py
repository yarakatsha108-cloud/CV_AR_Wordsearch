"""Watch read_letters decide one letter, step by step.

python -m ar_wordsearch.Try_Read_Letters ت
python -m ar_wordsearch.Try_Read_Letters ث --blur 3
"""

import argparse
import sys

import cv2 as cv
import numpy as np

from . import Arabic_Letters as A


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("letter", nargs="?", default="ت")
    parser.add_argument("--blur", type=float, default=0.0, help="blur the cell, for example 3")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.letter not in A.LETTERS or len(args.letter) != 1:
        parser.error("write one of these letters: " + " ".join(A.LETTERS))

    # Draw with the first font and read with the others, so the test is fair.
    fonts = A.available_fonts()
    cell = A.in_cell(A.draw_letter(args.letter, fonts[0], 80), 120)
    if args.blur > 0:
        cell = cv.GaussianBlur(cell, (0, 0), args.blur)
    parts = A.separate(cell)
    if parts is None:
        print("separate found no letter in this cell.")
        return
    item = A.describe(*parts)
    templates = fonts[1:]

    # The same calculation as read_letters, kept in separate steps so we can print it.
    vectors, aspects, holes = A.body_templates(templates)
    ncc = (A.body_vectors([item["canvas"]]) @ vectors.T)[0]
    width_cost = np.minimum(0.16 * np.abs(item["aspect"] - aspects), 0.16)
    hole_cost = 0.08 * np.abs(item["holes"] - holes)
    total = (ncc - width_cost - hole_cost).reshape(len(A.LETTERS), len(templates))
    best_font = total.argmax(axis=1)
    dots, side = A.count_dots(item, A.dot_unit([item])), A.dot_side(item)
    result = A.read_letters([item], templates)[0]

    print(f"\nTHE CELL     letter: {args.letter}   aspect: {item['aspect']:.2f}   "
          f"holes: {item['holes']}   dots: {dots}   side: {side}")

    print("\nSTEP 1: BODY   (ncc - width - holes = body)")
    for i in np.argsort(-total.max(axis=1), kind="stable")[:8]:
        k = i * len(templates) + best_font[i]
        print(f"  {A.LETTERS[i]}   {ncc[k]:.2f} - {width_cost[k]:.2f} - {hole_cost[k]:.2f} = {total[i].max():.2f}")

    print("\nSTEP 2: DOTS   (body of the group - dots cost = final)")
    for entry in A.read_letters([item], templates)[0]["candidates"]:
        expected = A.DOTS.get(entry["letter"], (0, None))
        print(f"  {entry['letter']}   {entry['ncc']:.2f} - {entry['ncc'] - entry['score']:.2f} = {entry['score']:.2f}"
              f"     expected dots: {expected[0]} {expected[1] or ''}")

    print(f"\nRESULT       {result['letter']}   score: {result['score']:.2f}   "
          f"margin: {result['margin']:.2f}   {result['quality']}\n")

    # Picture: the cell, its body, its dots. Ink is white in the last two.
    tiles = [cell] + [cv.resize(np.uint8(part > 0) * 255, (120, 120), interpolation=cv.INTER_NEAREST)
                      for part in parts]
    named = []
    for name, tile in zip(("cell", "body", "dots"), tiles):
        tile = cv.copyMakeBorder(cv.resize(tile, (240, 240), interpolation=cv.INTER_NEAREST),
                                 40, 10, 10, 10, cv.BORDER_CONSTANT, value=120)
        cv.putText(tile, name, (12, 28), cv.FONT_HERSHEY_SIMPLEX, 0.8, 255, 2, cv.LINE_AA)
        named.append(tile)
    picture = np.hstack(named)
    cv.imwrite("try_read_letters.png", picture)
    if not args.no_window:
        cv.imshow("read_letters", picture)
        print("Press any key on the picture to close it.")
        cv.waitKey(0)
        cv.destroyAllWindows()


if __name__ == "__main__":
    main()