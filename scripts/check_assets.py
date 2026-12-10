"""检查手势识别与 NIMBLE 复现所需的外部资源是否已就绪。"""

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def check_group(title, paths):
    missing = [path for path in paths if not (ROOT / path).is_file()]
    if missing:
        print(f"[MISSING] {title}")
        for path in missing:
            print(f"  - {path}")
    else:
        print(f"[READY] {title}")
    return not missing


def check_hagrid_data():
    archive = ROOT / "data/raw/downloads/hagrid-sample-30k-384p.zip"
    image_dir = ROOT / "data/raw/hagrid_pilot"
    image_count = sum(
        1
        for path in image_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ) if image_dir.is_dir() else 0
    source_ready = archive.is_file() or image_count >= 400
    processed_paths = [
        "data/processed/hagrid_pilot/split.csv",
        "data/processed/hagrid_pilot/manifest.csv",
        "data/processed/hagrid_pilot/landmarks.json",
        "data/processed/hagrid_pilot/provenance.json",
    ]
    processed_missing = [path for path in processed_paths if not (ROOT / path).is_file()]
    if source_ready and not processed_missing:
        print("[READY] B HaGRID pilot source and processed files")
        return True

    print("[MISSING] B HaGRID pilot reproduction data")
    if not source_ready:
        print("  - provide data/raw/downloads/hagrid-sample-30k-384p.zip or at least 400 images under data/raw/hagrid_pilot/")
    for path in processed_missing:
        print(f"  - {path}")
    return False


def main():
    results = [
        check_group("Camera hand-landmarker model", ["models/hand_landmarker.task"]),
        check_hagrid_data(),
        check_group(
            "NIMBLE model assets",
            [
                "NIMBLE_model/assets/NIMBLE_DICT_9137.pkl",
                "NIMBLE_model/assets/NIMBLE_TEX_DICT.pkl",
                "NIMBLE_model/assets/NIMBLE_MANO_VREG.pkl",
                "NIMBLE_model/assets/NIMBLE_TEX_FUV.pkl",
            ],
        ),
    ]
    if not all(results):
        print("\nSee README.md and the relevant member notes for setup instructions.")
        return 1
    print("\nAll required external assets are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
