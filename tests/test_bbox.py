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

    def test_same_coordinates_in_different_references(self):
        box = [100, 100, 500, 500]
        for target in (None, box):
            a = {"id": "A", "from": "ref_image_0", "src_bbox": box, "tgt_bbox": target}
            b = {**a, "id": "B", "from": "ref_image_1"}
            self.check_matches([a, b], [dict(a, id="red", desc="red"), dict(b, id="blue", desc="blue")])

    def test_shared_destination_with_distinct_sources(self):
        a = {"id": "A", "from": "ref_image_0", "src_bbox": [0, 0, 100, 100], "tgt_bbox": [200, 200, 300, 300]}
        b = {**a, "id": "B", "src_bbox": [0, 4, 100, 104]}
        self.check_matches([a, b], [dict(a, id="red", desc="red"), dict(b, id="blue", desc="blue")])

    def test_each_locked_box_must_meet_the_threshold(self):
        lock = {"id": "A", "from": "ref_image_0", "src_bbox": [0, 0, 100, 100], "tgt_bbox": [0, 0, 100, 100]}
        # A perfect target match must not compensate for a source IoU of 0.89.
        for width, expected in ((89, "<red>"), (90, "<A>")):
            row = dict(lock, id="red", src_bbox=[0, 0, 100, width], desc="red")
            caption, _ = bbox.split(bbox.reconcile("<red> " + json.dumps([row]), [lock]))
            self.assertEqual(caption, expected)

    def test_source_only_lock_uses_source_even_when_moved(self):
        lock = {"id": "A", "from": "ref_image_0", "src_bbox": [0, 0, 100, 100], "tgt_bbox": None}
        moved = dict(lock, id="red", tgt_bbox=[500, 500, 600, 600], desc="red")
        caption, out = bbox.split(bbox.reconcile("<red> " + json.dumps([moved]), [lock]))
        self.assertEqual(caption, "<A>")
        self.assertEqual(out, [dict(lock, desc="red")])

    def test_source_cannot_match_another_objects_destination(self):
        lock = {"id": "A", "from": "ref_image_0", "src_bbox": [0, 0, 100, 100], "tgt_bbox": None}
        moved = dict(lock, id="blue", src_bbox=[500, 500, 600, 600], tgt_bbox=lock["src_bbox"], desc="blue")
        caption, out = bbox.split(bbox.reconcile("<blue> " + json.dumps([moved]), [lock]))
        self.assertEqual(caption, "<blue>")
        self.assertEqual(out, [dict(lock, desc=""), moved])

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
