"""缓存 MediaPipe 0.10.21 检测结果，供两种分类方法共同使用。"""
import argparse
import json
from pathlib import Path

from .experiment import read_manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    parser.add_argument("output")
    parser.add_argument("--image-root", default=".")
    args = parser.parse_args()
    import cv2
    import mediapipe as mp

    cache = {}
    rows = read_manifest(args.manifest)
    with mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2,
                                  min_detection_confidence=0.5) as detector:
        for row in rows:
            path = Path(args.image_root) / row["image_path"]
            frame = cv2.imread(str(path))
            if frame is None:
                raise ValueError(f"无法读取图像： {path}")
            height, width = frame.shape[:2]
            if float(row["x2"]) > width or float(row["y2"]) > height:
                raise ValueError(f"目标框超出图像尺寸： {path}")
            result = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            hands = []
            for index, hand in enumerate(result.multi_hand_landmarks or []):
                landmarks = [dict(x=p.x, y=p.y, z=p.z) for p in hand.landmark]
                xs, ys = [p.x * width for p in hand.landmark], [p.y * height for p in hand.landmark]
                hands.append(dict(landmarks=landmarks, bbox=[min(xs), min(ys), max(xs), max(ys)],
                                  mediapipe_handedness=result.multi_handedness[index].classification[0].label))
            cache[row["image_id"]] = dict(width=width, height=height, mirrored=False, hands=hands)
    Path(args.output).write_text(json.dumps(cache, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
