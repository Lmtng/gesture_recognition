"""按参与者划分样本，并使用共享关键点缓存进行离线评价。"""
import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from .classification import LABELS, classify_gesture


def read_manifest(path):
    rows = list(csv.DictReader(Path(path).open(newline="", encoding="utf-8")))
    required = {"image_id", "image_path", "participant_id", "label", "x1", "y1", "x2", "y2"}
    seen = set()
    if not rows:
        raise ValueError("样本清单为空")
    for row in rows:
        if not required.issubset(row) or any(not row[k] for k in required):
            raise ValueError(f"以下列必须存在且非空： {sorted(required)}")
        if row["image_id"] in seen:
            raise ValueError("image_id 必须唯一标识目标手样本")
        seen.add(row["image_id"])
        if row["label"] not in LABELS:
            raise ValueError(f"不支持的类别： {row['label']}")
        box = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
        import math
        if not all(math.isfinite(v) for v in box) or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3]):
            raise ValueError("目标框必须使用有限像素坐标且面积为正")
    return rows


def write_csv(path, rows, fields):
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def split_manifest(rows, test_fraction=0.3, seed=42, per_class=None):
    if not 0 < test_fraction < 1:
        raise ValueError("测试比例必须在 0 与 1 之间")
    if per_class is not None and per_class < 1:
        raise ValueError("每类样本数必须为正数")
    participants = sorted({r["participant_id"] for r in rows})
    if len(participants) < 2:
        raise ValueError("至少需要两名参与者")
    rng = random.Random(seed)
    rng.shuffle(participants)
    n = max(1, min(len(participants) - 1, round(len(participants) * test_fraction)))
    test = set(participants[:n])
    result = []
    for split in ("development", "test"):
        for label in LABELS:
            group = [dict(r, split=split) for r in sorted(rows, key=lambda r: r["image_id"])
                     if r["label"] == label and ((r["participant_id"] in test) == (split == "test"))]
            rng.shuffle(group)
            if len(group) < (per_class or 1):
                raise ValueError(f"{split}/{label} 样本不足，请增加参与者或减少抽样数")
            result.extend(group[:per_class] if per_class else group)
    return result


def validate_split(rows):
    if any(r.get("split") not in ("development", "test") for r in rows):
        raise ValueError("每行必须指定 development 或 test 分组")
    dev = {r["participant_id"] for r in rows if r["split"] == "development"}
    test = {r["participant_id"] for r in rows if r["split"] == "test"}
    if not dev or not test or dev & test:
        raise ValueError("两组都必须存在，且参与者不得重叠")


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0


def evaluate(rows, cache, split="test", min_iou=0.1):
    validate_split(rows)
    if split not in ("development", "test") or not 0 < min_iou <= 1:
        raise ValueError("分组或最低交并比无效")
    predictions = []
    for row in rows:
        if row["split"] != split:
            continue
        # 缓存缺项属于流程错误，不计为漏检。
        entry = cache[row["image_id"]]
        target = [float(row[k]) for k in ("x1", "y1", "x2", "y2")]
        hands = entry["hands"]
        hand = max(hands, key=lambda h: iou(target, h["bbox"]), default=None)
        overlap = iou(target, hand["bbox"]) if hand else 0
        if overlap < min_iou:
            hand = None
        for method in ("position", "angle"):
            predicted = classify_gesture(hand["landmarks"], entry["width"], entry["height"], method) if hand else "missed"
            outcome = "correct" if predicted == row["label"] else "missed" if predicted == "missed" else "unknown" if predicted == "unknown" else "wrong"
            predictions.append(dict(image_id=row["image_id"], image_path=row["image_path"], label=row["label"],
                                    method=method, prediction=predicted, outcome=outcome, target_iou=overlap))
    summary = []
    for method in ("position", "angle"):
        for label in (*LABELS, "all"):
            subset = [p for p in predictions if p["method"] == method and (label == "all" or p["label"] == label)]
            counts = Counter(p["outcome"] for p in subset)
            summary.append(dict(method=method, label=label, total=len(subset),
                                **{k: counts[k] for k in ("correct", "wrong", "unknown", "missed")},
                                accuracy=counts["correct"] / len(subset) if subset else ""))
    return predictions, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    split = commands.add_parser("split")
    split.add_argument("manifest")
    split.add_argument("output")
    split.add_argument("--seed", type=int, default=42)
    split.add_argument("--test-fraction", type=float, default=0.3)
    split.add_argument("--per-class", type=int)
    test = commands.add_parser("evaluate")
    test.add_argument("manifest")
    test.add_argument("cache")
    test.add_argument("output_dir")
    test.add_argument("--split", choices=("development", "test"), default="test")
    test.add_argument("--min-iou", type=float, default=0.1)
    args = parser.parse_args()
    rows = read_manifest(args.manifest)
    if args.command == "split":
        result = split_manifest(rows, args.test_fraction, args.seed, args.per_class)
        write_csv(args.output, result, list(result[0]))
    else:
        cache = json.loads(Path(args.cache).read_text())
        predictions, summary = evaluate(rows, cache, args.split, args.min_iou)
        out = Path(args.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        write_csv(out / "predictions.csv", predictions, list(predictions[0]))
        write_csv(out / "summary.csv", summary, list(summary[0]))
        failures = [dict(p, explanation="") for p in predictions if p["outcome"] != "correct"]
        write_csv(out / "failure_review.csv", failures, [*predictions[0], "explanation"])
        (out / "settings.json").write_text(json.dumps(vars(args), indent=2))


if __name__ == "__main__":
    main()
