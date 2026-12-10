"""使用真实 MediaPipe 关键点对象检查已保存的接口样本。

在仓库根目录运行：PYTHONPATH=src .venv/bin/python scripts/verify_classifier_interface.py
本脚本验证共享分类接口，不代表成员 A 摄像头程序的联调结果。
"""
import json
from pathlib import Path
from mediapipe.framework.formats import landmark_pb2
from gesture_recognition.classification import classify_gesture


def main():
    fixture = json.loads(Path('tests/fixtures/gesture_samples.json').read_text(encoding='utf-8'))
    checked = 0
    for sample in fixture['samples']:
        hand = landmark_pb2.NormalizedLandmarkList(
            landmark=[landmark_pb2.NormalizedLandmark(**p) for p in sample['landmarks']])
        for method, expected in sample['expected'].items():
            actual = classify_gesture(hand.landmark, sample['width'], sample['height'], method)
            if actual != expected:
                raise AssertionError(f"{sample['image_id']} / {method}: {actual} != {expected}")
            checked += 1
    print(f'{len(fixture["samples"])} gesture samples: {checked} interface checks passed.')


if __name__ == '__main__':
    main()
