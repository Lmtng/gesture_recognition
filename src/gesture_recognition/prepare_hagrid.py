"""从 cj-mills HaGRID 30k/384p 压缩包准备四类手势预实验。"""
import argparse
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import zipfile

from .classification import LABELS
from .experiment import split_manifest, write_csv

ARCHIVE_SHA256 = "575efb79315ee0de1415bbbacb0ded975ad156cb7c43b1538f27a91c29134861"
SOURCE = "https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p"


def target_row(image_id, image_path, annotation, width, height):
    """每张图像仅保留一个明确的项目手势目标，忽略 no_gesture。"""
    if not annotation.get("user_id"):
        raise ValueError(f"缺少参与者编号： {image_id}")
    if len(annotation["labels"]) != len(annotation["bboxes"]):
        raise ValueError(f"标注框与标签数量不一致： {image_id}")
    targets = [(label, box) for label, box in zip(annotation["labels"], annotation["bboxes"])
               if label in LABELS]
    if len(targets) != 1:
        return None
    label, (x, y, w, h) = targets[0]
    if not (0 <= x < 1 and 0 <= y < 1 and w > 0 and h > 0 and x + w <= 1.000001 and y + h <= 1.000001):
        raise ValueError(f"归一化标注框无效： {image_id}")
    return dict(image_id=image_id, image_path=image_path, participant_id=annotation["user_id"], label=label,
                x1=x * width, y1=y * height, x2=min(1, x+w) * width, y2=min(1, y+h) * height)


def prepare(archive, raw_dir, processed_dir, per_class=50, seed=42):
    from PIL import Image
    archive, raw_dir, processed_dir = map(Path, (archive, raw_dir, processed_dir))
    with archive.open("rb") as handle:
        hasher = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
        digest = hasher.hexdigest()
    if digest != ARCHIVE_SHA256:
        raise ValueError("压缩包 SHA-256 与已核验镜像不符，停止处理未知输入")
    raw_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
        annotations = {}
        for label in LABELS:
            matches = [n for n in names if PurePosixPath(n).name == f"{label}.json" and "ann_train_val" in n]
            if len(matches) != 1:
                raise ValueError(f"类别 {label} 应有一个标注文件，实际找到 {matches}")
            source = bundle.read(matches[0])
            (raw_dir / f"{label}.json").write_bytes(source)
            for image_id, annotation in json.loads(source).items():
                if image_id in annotations and annotations[image_id] != annotation:
                    raise ValueError(f"标注冲突： {image_id}")
                annotations[image_id] = annotation
        rows, image_members = [], {}
        for name in sorted(names):
            path = PurePosixPath(name)
            if path.suffix.lower() not in (".jpg", ".jpeg", ".png") or path.parent.name not in {f"train_val_{x}" for x in LABELS}:
                continue
            image_id = path.stem
            if image_id not in annotations:
                raise ValueError(f"缺少标注： {image_id}")
            if image_id in image_members:
                raise ValueError(f"图像编号重复： {image_id}")
            with Image.open(io.BytesIO(bundle.read(name))) as image:
                width, height = image.size
            relative = f"{path.parent.name}/{path.name}"
            row = target_row(image_id, relative, annotations[image_id], width, height)
            if row:
                rows.append(row)
                image_members[image_id] = name
        selected = split_manifest(rows, seed=seed, per_class=per_class)
        for row in selected:
            destination = raw_dir / row["image_path"]
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(bundle.read(image_members[row["image_id"]]))
    write_csv(processed_dir / "split.csv", selected, list(selected[0]))
    manifest = [{k: v for k, v in r.items() if k != "split"} for r in selected]
    write_csv(processed_dir / "manifest.csv", manifest, list(manifest[0]))
    provenance = dict(source=SOURCE, archive_sha256=digest, original_source="https://github.com/hukenovs/hagrid/tree/Hagrid_v1",
                      resolution="384p 缩放镜像", seed=seed, test_fraction=0.3, per_class_per_split=per_class,
                      available_targets=len(rows), selected_targets=len(selected),
                      label_mapping={label: label for label in LABELS},
                      target_policy="每张图像仅包含一个支持类别的目标手，允许另有 no_gesture 手",
                      purpose="用于预实验流程验证，不代表完整数据集基准")
    (processed_dir / "provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive")
    parser.add_argument("--raw-dir", default="data/raw/hagrid_pilot")
    parser.add_argument("--processed-dir", default="data/processed/hagrid_pilot")
    parser.add_argument("--per-class", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    prepare(args.archive, args.raw_dir, args.processed_dir, args.per_class, args.seed)


if __name__ == "__main__":
    main()
