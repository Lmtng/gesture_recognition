"""从仓库根目录设置 PYTHONPATH=src 后运行。按 S 导出，按 R 录像。"""
import argparse
import importlib
import json
import os
import time
from datetime import datetime
from pathlib import Path

import cv2
import mediapipe as mp

from .drawing import draw_hand

ROOT = Path(__file__).resolve().parents[3]
WINDOW = "zqq - Hand Tracking"


def make_sample(result, frame, mirrored, swap_handedness, timestamp_ms):
    """所有关键点均对应绘制叠加内容之前的原始保存帧。"""
    hands = []
    for index, landmarks in enumerate(result.hand_landmarks):
        category = result.handedness[index][0]
        label = category.category_name
        if swap_handedness:
            label = {"Left": "Right", "Right": "Left"}.get(label, label)
        hands.append({
            "hand_index": index,
            "handedness": label,
            "raw_handedness": category.category_name,
            "handedness_score": float(category.score),
            "landmarks": [
                {"id": i, "x": float(p.x), "y": float(p.y), "z": float(p.z)}
                for i, p in enumerate(landmarks)
            ],
        })
    height, width = frame.shape[:2]
    return {
        "schema_version": 1,
        "width": width,
        "height": height,
        "mirrored": mirrored,
        "swap_handedness": swap_handedness,
        "timestamp_ms": timestamp_ms,
        "hands": hands,
    }


def classify_sample(sample, classifier):
    """为当前帧逐手保存分类结果，供显示与导出共同使用。"""
    for hand in sample["hands"]:
        # 每帧重新计算，不把上一帧的结果沿用到本帧。
        hand.pop("gesture", None)
        if classifier is not None:
            hand["gesture"] = str(classifier(
                hand["landmarks"], sample["width"], sample["height"]))
    return sample


def draw_sample(display, sample, landmarks_per_hand):
    """按检测顺序绘制每只手及其自身的分类结果。"""
    if len(sample["hands"]) != len(landmarks_per_hand):
        raise ValueError("样本手数与绘制关键点组数不一致")
    for hand, landmarks in zip(sample["hands"], landmarks_per_hand):
        label = hand["handedness"]
        if "gesture" in hand:
            label += " / " + hand["gesture"]
        draw_hand(display, landmarks, label)


def save_sample(frame, sample, directory):
    directory.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    image_path = directory / (name + ".png")
    json_path = image_path.with_suffix(".json")
    temporary_json = json_path.with_suffix(".json.tmp")
    success, encoded = cv2.imencode(".png", frame)
    if not success:
        raise RuntimeError("样例图像编码失败")
    payload = dict(sample, image_file=image_path.name)
    try:
        encoded.tofile(str(image_path))
        temporary_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary_json.replace(json_path)
    except Exception:
        image_path.unlink(missing_ok=True)
        temporary_json.unlink(missing_ok=True)
        raise
    print(f"已保存样例： {json_path}", flush=True)
    return json_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model", type=Path, default=ROOT / "models/hand_landmarker.task")
    parser.add_argument("--output", type=Path, default=ROOT / "data/processed/zqq")
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--swap-handedness", action="store_true", help="核对实际左右手后交换标签")
    parser.add_argument("--classifier", help="分类函数路径：package.module:function，接收关键点、宽、高")
    args = parser.parse_args()
    if not args.model.is_file():
        parser.error(f"缺少模型： {args.model}")
    classify = None
    if args.classifier:
        module, function = args.classifier.split(":", 1)
        classify = getattr(importlib.import_module(module), function)
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=args.model.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.6,
        min_hand_presence_confidence=0.6,
        min_tracking_confidence=0.6,
    )
    backend = cv2.CAP_MSMF if os.name == "nt" else cv2.CAP_ANY
    capture = cv2.VideoCapture(args.camera, backend)
    writer = None
    recording_path = None
    try:
        if not capture.isOpened():
            raise RuntimeError(f"无法打开摄像头 {args.camera}")
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(WINDOW, 960, 540)
        start = time.perf_counter()
        previous_timestamp = -1
        with mp.tasks.vision.HandLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("摄像头已打开，但读取图像失败")
                if not args.no_mirror:
                    frame = cv2.flip(frame, 1)
                timestamp = max(previous_timestamp + 1, int((time.perf_counter() - start) * 1000))
                previous_timestamp = timestamp
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                result = landmarker.detect_for_video(image, timestamp)
                sample = make_sample(result, frame, not args.no_mirror, args.swap_handedness, timestamp)
                classify_sample(sample, classify)
                display = frame.copy()
                draw_sample(display, sample, result.hand_landmarks)
                status = f"Hands: {len(sample['hands'])} | S: save | R: record | Q: quit"
                if writer is not None:
                    status += " | REC"
                    writer.write(display)
                cv2.putText(display, status, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (80, 230, 100), 2, cv2.LINE_AA)
                cv2.imshow(WINDOW, display)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                if key in (ord("s"), ord("S")):
                    save_sample(frame, sample, args.output)
                if key in (ord("r"), ord("R")):
                    if writer is not None:
                        writer.release()
                        writer = None
                        print(f"录像已保存： {recording_path}", flush=True)
                    else:
                        args.output.mkdir(parents=True, exist_ok=True)
                        recording_path = args.output / (datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".avi")
                        writer = cv2.VideoWriter(str(recording_path), cv2.VideoWriter_fourcc(*"MJPG"), 20.0, (sample["width"], sample["height"]))
                        if not writer.isOpened():
                            raise RuntimeError("无法创建录像")
                        print(f"正在录像： {recording_path}", flush=True)
    finally:
        if writer is not None:
            writer.release()
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

