import math
import unittest

from gesture_recognition.classification import classify_gesture
from gesture_recognition.experiment import evaluate, split_manifest, validate_split


def landmarks(states):
    p = [(0.5, 0.85)] * 21
    for index, extended in enumerate(states):
        x = 0.35 + index * 0.1
        base = 5 + index * 4
        joints = [(x, .6), (x, .45), (x, .30), (x, .15)] if extended else [(x, .6), (x, .45), (x + .04, .52), (x + .03, .64)]
        p[base:base + 4] = joints
    return p


class ClassificationTests(unittest.TestCase):
    def test_labels_and_rotation(self):
        for label, states in [("palm", [1, 1, 1, 1]), ("fist", [0, 0, 0, 0]),
                              ("one", [1, 0, 0, 0]), ("peace", [1, 1, 0, 0])]:
            for method in ("position", "angle"):
                for theta in (0, .7, 2.2):
                    points = landmarks(states)
                    rotated = [((x-.5)*math.cos(theta)-(y-.5)*math.sin(theta)+.5,
                                (x-.5)*math.sin(theta)+(y-.5)*math.cos(theta)+.5) for x, y in points]
                    self.assertEqual(classify_gesture(rotated, 500, 500, method), label)
                    # 镜像和非方形图像归一化应保持实际几何关系。
                    self.assertEqual(classify_gesture([(1-x, y/2) for x, y in rotated], 500, 1000, method), label)

    def test_unknown_and_invalid(self):
        for method in ("position", "angle"):
            self.assertEqual(classify_gesture(landmarks([0, 1, 0, 0]), 500, 500, method), "unknown")
            self.assertEqual(classify_gesture([(0, 0)] * 21, 500, 500, method), "unknown")
        with self.assertRaises(ValueError):
            classify_gesture([], 500, 500)
        with self.assertRaises(ValueError):
            classify_gesture([(float("nan"), 0)] * 21, 500, 500)


class ExperimentTests(unittest.TestCase):
    def rows(self):
        return [dict(image_id=f"{person}-{label}", image_path="sample.jpg", participant_id=str(person),
                     label=label, x1="0", y1="0", x2="500", y2="500")
                for person in range(10) for label in ("palm", "fist", "one", "peace")]

    def test_split_reproducible_and_disjoint(self):
        rows = split_manifest(self.rows(), per_class=2)
        self.assertEqual(rows, split_manifest(self.rows(), per_class=2))
        validate_split(rows)
        self.assertEqual(len(rows), 16)
        rows[0]["participant_id"] = rows[-1]["participant_id"]
        with self.assertRaises(ValueError):
            validate_split(rows)

    def test_evaluation_counts_all_images_and_matches_target(self):
        rows = split_manifest(self.rows(), per_class=1)
        cache = {r["image_id"]: dict(width=500, height=500, hands=[]) for r in rows}
        test = [r for r in rows if r["split"] == "test"]
        # 每种方法各包含一例认对、错分、待判定与漏检。
        for row, states in zip(test[:3], ([1, 1, 1, 1], [1, 1, 1, 1], [0, 1, 0, 0])):
            cache[row["image_id"]]["hands"] = [
                dict(bbox=[600, 600, 900, 900], landmarks=landmarks([0, 0, 0, 0])),
                dict(bbox=[0, 0, 500, 500], landmarks=landmarks(states))]
        predictions, summary = evaluate(rows, cache)
        self.assertEqual(len(predictions), 8)
        for record in [r for r in summary if r["label"] == "all"]:
            self.assertEqual(record["accuracy"], .25)
            self.assertEqual([record[k] for k in ("correct", "wrong", "unknown", "missed")], [1, 1, 1, 1])
        del cache[test[0]["image_id"]]
        with self.assertRaises(KeyError):
            evaluate(rows, cache)


class PreparationTests(unittest.TestCase):
    def test_annotation_conversion_and_participant_preservation(self):
        from gesture_recognition.prepare_hagrid import target_row
        annotation = dict(user_id="real-subject", labels=["no_gesture", "peace"],
                          bboxes=[[0, 0, .1, .1], [.2, .3, .4, .5]])
        row = target_row("id", "peace/id.jpg", annotation, 800, 400)
        self.assertEqual(row["participant_id"], "real-subject")
        self.assertEqual(row["label"], "peace")
        self.assertEqual([row[k] for k in ("x1", "y1", "x2", "y2")], [160, 120, 480.00000000000006, 320])
        annotation["labels"][0] = "palm"
        self.assertIsNone(target_row("id", "path", annotation, 800, 400))
        del annotation["user_id"]
        with self.assertRaises(ValueError):
            target_row("id", "path", annotation, 800, 400)


if __name__ == "__main__":
    unittest.main()
