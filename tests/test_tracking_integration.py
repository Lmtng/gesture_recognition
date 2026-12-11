"""验证跟踪模块与冻结分类器的离线联调，不代替真实摄像头验收。"""
import json
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from gesture_recognition.classification import classify_gesture
from gesture_recognition.tracking.camera import (
    classify_sample, draw_sample, make_sample, save_sample,
)


class TrackingIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = Path(__file__).resolve().parent / 'fixtures/gesture_samples.json'
        cls.fixtures = {s['label']: s for s in json.loads(path.read_text(encoding='utf-8'))['samples']}

    def result(self, labels):
        # 将各样本的像素几何缩放到共同画布，保持长宽比例。
        width, height = 1280, 720
        hands = []
        for index, label in enumerate(labels):
            sample = self.fixtures[label]
            scale = min(500 / sample['width'], 600 / sample['height'])
            hands.append([SimpleNamespace(
                x=(p['x'] * sample['width'] * scale + index * 600) / width,
                y=p['y'] * sample['height'] * scale / height, z=p['z'])
                for p in sample['landmarks']])
        return SimpleNamespace(hand_landmarks=hands, handedness=[[
            SimpleNamespace(category_name='Left' if i == 0 else 'Right', score=.99)]
            for i in range(len(hands))])

    def sample(self, labels, swap=False):
        result = self.result(labels)
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        return frame, result, make_sample(result, frame, True, swap, 10)

    def test_two_hands_and_detection_order(self):
        for labels in (['palm', 'fist'], ['fist', 'palm'], ['one', 'peace']):
            for method in ('position', 'angle'):
                frame, result, sample = self.sample(labels)
                classify_sample(sample, partial(classify_gesture, method=method))
                self.assertEqual([h['gesture'] for h in sample['hands']], labels)
                with patch('gesture_recognition.tracking.camera.draw_hand') as draw:
                    draw_sample(frame, sample, result.hand_landmarks)
                    self.assertEqual(draw.call_count, 2)
                    for i, call in enumerate(draw.call_args_list):
                        self.assertIs(call.args[1], result.hand_landmarks[i])
                        self.assertEqual(call.args[2], sample['hands'][i]['handedness'] + ' / ' + labels[i])

    def test_empty_frame_does_not_reuse_previous_labels(self):
        _, _, previous = self.sample(['palm'])
        classify_sample(previous, classify_gesture)
        frame, result, empty = self.sample([])
        classify_sample(empty, classify_gesture)
        with patch('gesture_recognition.tracking.camera.draw_hand') as draw:
            draw_sample(frame, empty, result.hand_landmarks)
            draw.assert_not_called()
        self.assertEqual(empty['hands'], [])

    def test_saved_image_and_predictions_match(self):
        frame, _, sample = self.sample(['one', 'peace'], swap=True)
        classify_sample(sample, classify_gesture)
        self.assertEqual([h['handedness'] for h in sample['hands']], ['Right', 'Left'])
        with TemporaryDirectory() as directory:
            path = save_sample(frame, sample, Path(directory))
            saved = json.loads(path.read_text(encoding='utf-8'))
            self.assertEqual(saved['hands'], sample['hands'])
            self.assertTrue(np.array_equal(cv2.imread(str(path.with_suffix('.png'))), frame))
            for hand in saved['hands']:
                self.assertEqual(hand['gesture'], classify_gesture(hand['landmarks'], saved['width'], saved['height']))

    def test_classifier_disabled_removes_old_prediction(self):
        _, _, sample = self.sample(['palm'])
        classify_sample(sample, classify_gesture)
        classify_sample(sample, None)
        self.assertNotIn('gesture', sample['hands'][0])

    def test_mismatched_hand_counts_fail(self):
        frame, _, sample = self.sample(['palm'])
        with self.assertRaises(ValueError):
            draw_sample(frame, sample, [])


if __name__ == '__main__':
    unittest.main()
