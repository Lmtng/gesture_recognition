"""Wrap one camera JSON sample in the keyed format expected by the NIMBLE fitter.

Run from the repository root, for example:
    python scripts/convert_camera_json_for_nimble.py \
        data/processed/zqq/capture.json \
        data/processed/a_to_c/landmarks.json \
        --sample-id a_hand_01 --handedness Right
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def _select_hand(
    hands: list[dict[str, Any]], handedness: str | None, parser: argparse.ArgumentParser
) -> dict[str, Any]:
    if not hands:
        parser.error("输入 JSON 的 hands 列表为空，没有检测到手。")

    if handedness is None:
        if len(hands) != 1:
            sides = ", ".join(str(hand.get("handedness", "unknown")) for hand in hands)
            parser.error(
                f"输入包含 {len(hands)} 只手（{sides}），请用 --handedness Left 或 Right 选择一只。"
            )
        return hands[0]

    matches = [hand for hand in hands if hand.get("handedness") == handedness]
    if len(matches) != 1:
        parser.error(
            f"按 handedness={handedness} 应找到一只手，实际找到 {len(matches)} 只。"
        )
    return matches[0]


def _validate_landmarks(hand: dict[str, Any], parser: argparse.ArgumentParser) -> None:
    points = hand.get("landmarks")
    if not isinstance(points, list) or len(points) != 21:
        parser.error("所选手的 landmarks 必须包含 21 个关键点。")

    ids = [point.get("id") for point in points if isinstance(point, dict)]
    if len(ids) != 21 or ids != list(range(21)):
        parser.error("landmarks 必须是字典列表，并按 id 0–20 顺序排列。")

    for index, point in enumerate(points):
        for axis in ("x", "y"):
            value = point.get(axis)
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                parser.error(f"关键点 {index} 的 {axis} 必须是有限数值。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_json", type=Path, help="A 摄像头程序导出的单样本 JSON")
    parser.add_argument("output_json", type=Path, help="写入 C/NIMBLE 格式 JSON 的路径")
    parser.add_argument(
        "--sample-id",
        default="a_hand_01",
        help="NIMBLE 拟合脚本使用的顶层样本编号（默认：a_hand_01）",
    )
    parser.add_argument(
        "--handedness",
        choices=("Left", "Right"),
        help="按修正后的 handedness 选择手；输入只有一只手时可省略",
    )
    parser.add_argument(
        "--force", action="store_true", help="目标文件已存在时允许覆盖"
    )
    args = parser.parse_args()

    source = args.input_json.expanduser().resolve()
    destination = args.output_json.expanduser().resolve()
    if source == destination:
        parser.error("输出路径不能与原始输入 JSON 相同。")
    if not source.is_file():
        parser.error(f"找不到输入文件：{source}")
    if destination.exists() and not args.force:
        parser.error(f"输出文件已存在：{destination}；换一个路径或使用 --force。")

    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        parser.error(f"无法读取输入 JSON：{exc}")

    if not isinstance(payload, dict):
        parser.error("输入 JSON 顶层必须是对象。")
    width, height = payload.get("width"), payload.get("height")
    if not isinstance(width, int) or not isinstance(height, int) or width <= 0 or height <= 0:
        parser.error("输入 JSON 必须包含正整数 width 和 height。")

    hands = payload.get("hands")
    if not isinstance(hands, list) or any(not isinstance(hand, dict) for hand in hands):
        parser.error("输入 JSON 必须包含 hands 字典列表。")
    hand = dict(_select_hand(hands, args.handedness, parser))
    _validate_landmarks(hand, parser)

    # Keep both labels: handedness is A's corrected display label, while
    # mediapipe_handedness records MediaPipe's original label for C's report.
    hand["mediapipe_handedness"] = hand.get("raw_handedness")
    sample = {
        "width": width,
        "height": height,
        "mirrored": bool(payload.get("mirrored", False)),
        "hands": [hand],
    }
    if "timestamp_ms" in payload:
        sample["timestamp_ms"] = payload["timestamp_ms"]

    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps({args.sample_id: sample}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"已转换样本 {args.sample_id}，选中手侧：{hand.get('handedness', 'unknown')}")
    print(f"输出文件：{destination}")


if __name__ == "__main__":
    main()
