import json
import unittest
from itertools import permutations

from flux3 import bbox


def balloon(name, x, desc=""):
    return {"id": name, "bbox": [100, x, 500, x + 400], "desc": desc}


class ReconcileTest(unittest.TestCase):
    def check_matches(self, locked, rows):
        # All permutations describe the same two objects. Only the table order changes.
        colors = {"A": "red", "B": "blue"}
        for locks in permutations(locked):
            for order in permutations(rows):
                text = "A red balloon <red> and a blue balloon <blue>. " + json.dumps(order)
                caption, out = bbox.split(bbox.reconcile(text, locks))
                self.assertEqual(caption, "A red balloon <A> and a blue balloon <B>.")
                self.assertEqual(out, [{**lock, "desc": colors[lock["id"]]} for lock in locks])

    def test_overlapping_boxes(self):
        self.check_matches(
            [balloon("A", 100), balloon("B", 110)],
            [balloon("red", 100, "red"), balloon("blue", 110, "blue")],
        )

    def test_only_one_candidate_for_second_box(self):
        # A prefers blue, but only blue meets the threshold for B.
        self.check_matches(
            [balloon("A", 100), balloon("B", 120)],
            [balloon("red", 81, "red"), balloon("blue", 105, "blue")],
        )

    def test_ties_are_stable(self):
        locked = [balloon("A", 100), balloon("B", 100)]
        rows = [balloon("red", 100, "red"), balloon("blue", 100, "blue")]
        forward = bbox.reconcile("<red> <blue> " + json.dumps(rows), locked)
        reverse = bbox.reconcile("<red> <blue> " + json.dumps(rows[::-1]), locked)
        self.assertEqual(forward, reverse)

    def test_existing_id_takes_precedence(self):
        locked = [balloon("A", 100), balloon("B", 110)]
        rows = [balloon("A", 110, "red"), balloon("blue", 100, "blue")]
        caption, out = bbox.split(bbox.reconcile("<A> <blue> " + json.dumps(rows), locked))
        self.assertEqual(caption, "<A> <B>")
        self.assertEqual(out, [balloon("A", 100, "red"), balloon("B", 110, "blue")])

    def test_unmatched_row_is_preserved(self):
        locked = [balloon("A", 100, "red")]
        extra = balloon("blue", 130, "blue")
        caption, out = bbox.split(bbox.reconcile("<A> <blue> " + json.dumps([extra]), locked))
        self.assertEqual(caption, "<A> <blue>")
        self.assertEqual(out, [*locked, extra])
