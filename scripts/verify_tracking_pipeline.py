"""用已保存图像验证视频检测、逐手分类、绘制与导出流程，不访问摄像头。"""
import argparse
from functools import partial
import json
from pathlib import Path

import cv2
import mediapipe as mp

from gesture_recognition.classification import classify_gesture
from gesture_recognition.tracking.camera import classify_sample, draw_sample, make_sample, save_sample


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, default=Path('data/raw/c_samples/c_hand_01.jpg'), help='输入图像')
    parser.add_argument('--model', type=Path, default=Path('models/hand_landmarker.task'), help='检测模型')
    parser.add_argument('--output', type=Path, default=Path('data/processed/tracking_integration'), help='本地验证产物目录')
    parser.add_argument('--method', choices=('position', 'angle'), default='angle', help='分类方法')
    args = parser.parse_args()
    frame = cv2.imread(str(args.image))
    if frame is None:
        parser.error(f'无法读取图像：{args.image}')
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=args.model.read_bytes()),
        running_mode=mp.tasks.vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=.6, min_hand_presence_confidence=.6,
        min_tracking_confidence=.6)
    classifier = partial(classify_gesture, method=args.method)
    counts = []
    with mp.tasks.vision.HandLandmarker.create_from_options(options) as detector:
        # 同一图像作为两个连续帧，仅验证视频接口，不模拟真实运动。
        for timestamp in (0, 33):
            result = detector.detect_for_video(mp.Image(
                image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), timestamp)
            sample = make_sample(result, frame, False, False, timestamp)
            classify_sample(sample, classifier)
            display = frame.copy()
            draw_sample(display, sample, result.hand_landmarks)
            counts.append(len(sample['hands']))
    if not sample['hands']:
        raise RuntimeError('样例未检测到手，无法完成分类链路验证，请更换清晰的手部图像')
    output = save_sample(frame, sample, args.output)
    saved = json.loads(output.read_text(encoding='utf-8'))
    for hand in saved['hands']:
        expected = classifier(hand['landmarks'], saved['width'], saved['height'])
        if hand['gesture'] != expected:
            raise AssertionError('导出分类结果与离线重算不一致')
    overlay = output.with_name(output.stem + '_overlay.png')
    success, encoded = cv2.imencode('.png', display)
    if not success:
        raise RuntimeError('叠加图编码失败')
    encoded.tofile(str(overlay))
    print(f'视频接口验证通过；两帧手数为 {counts}，方法为 {args.method}，导出结果与离线重算一致。')
    print('本检查不代表实时摄像头、左右手实测或连续运动验收通过。')


if __name__ == '__main__':
    main()
