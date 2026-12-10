"""Download the public model/data assets used by the project.

Examples (run from the repository root):
    python scripts/download_assets.py --assets camera
    python scripts/download_assets.py --assets hagrid
    python scripts/download_assets.py --assets all
"""

import argparse
import hashlib
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
# SHA-256 for the version-pinned official MediaPipe model bundle.
HAND_MODEL_SHA256 = "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1"
HAGRID_URL = (
    "https://huggingface.co/datasets/cj-mills/hagrid-sample-30k-384p/"
    "resolve/main/hagrid-sample-30k-384p.zip"
)
HAGRID_PATH = Path("data/raw/downloads/hagrid-sample-30k-384p.zip")
# Keep this synchronized with prepare_hagrid.ARCHIVE_SHA256.
HAGRID_SHA256 = "575efb79315ee0de1415bbbacb0ded975ad156cb7c43b1538f27a91c29134861"
HAND_MODEL_PATH = Path("models/hand_landmarker.task")
CHUNK_SIZE = 1024 * 1024


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_verified(url, relative_path, expected_sha256, force=False):
    destination = ROOT / relative_path
    partial = destination.with_name(destination.name + ".part")
    destination.parent.mkdir(parents=True, exist_ok=True)

    if destination.is_file():
        actual = sha256_file(destination)
        if actual == expected_sha256:
            print(f"Already verified; skipping: {relative_path}")
            return destination
        if actual != expected_sha256 and not force:
            raise RuntimeError(
                f"Existing file has an unexpected SHA-256: {relative_path}. "
                "Move it aside or rerun with --force to replace it."
            )

    offset = partial.stat().st_size if partial.is_file() and not force else 0
    headers = {"User-Agent": "gesture-recognition-assets/1.0"}
    if offset:
        headers["Range"] = f"bytes={offset}-"
    request = urllib.request.Request(url, headers=headers)

    try:
        response = urllib.request.urlopen(request, timeout=60)
    except urllib.error.HTTPError as error:
        if error.code == 416 and partial.is_file() and sha256_file(partial) == expected_sha256:
            partial.replace(destination)
            print(f"Verified resumed download: {relative_path}")
            return destination
        raise RuntimeError(f"Download failed ({error.code}): {url}") from error

    with response:
        append = offset > 0 and response.status == 206
        if offset and not append:
            print("Server did not resume the partial file; restarting download.")
            offset = 0
        mode = "ab" if append else "wb"
        total_header = response.headers.get("Content-Length")
        total = int(total_header) + offset if total_header and total_header.isdigit() else None
        downloaded = offset
        next_report = downloaded + 64 * 1024 * 1024
        started = time.monotonic()
        with partial.open(mode) as stream:
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                stream.write(chunk)
                downloaded += len(chunk)
                if downloaded >= next_report:
                    if total:
                        print(f"Downloaded {downloaded / 1024**2:.0f}/{total / 1024**2:.0f} MiB")
                    else:
                        print(f"Downloaded {downloaded / 1024**2:.0f} MiB")
                    next_report = downloaded + 64 * 1024 * 1024
        elapsed = max(time.monotonic() - started, 0.001)
        print(f"Download finished: {downloaded / 1024**2:.1f} MiB in {elapsed:.1f}s")

    actual = sha256_file(partial)
    if actual != expected_sha256:
        partial.unlink(missing_ok=True)
        raise RuntimeError(
            f"SHA-256 mismatch for {relative_path}: expected {expected_sha256}, got {actual}. "
            "The partial file was removed."
        )
    if relative_path == HAGRID_PATH and not zipfile.is_zipfile(partial):
        partial.unlink(missing_ok=True)
        raise RuntimeError("The downloaded HaGRID file passed hashing but is not a valid ZIP archive.")
    partial.replace(destination)
    print(f"Verified and saved: {relative_path}")
    return destination


def prepare_hagrid(archive, force=False):
    processed_dir = ROOT / "data/processed/hagrid_pilot"
    raw_dir = ROOT / "data/raw/hagrid_pilot"
    required = [
        processed_dir / "split.csv",
        processed_dir / "manifest.csv",
        processed_dir / "landmarks.json",
        processed_dir / "provenance.json",
    ]
    image_count = sum(
        1
        for path in raw_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    ) if raw_dir.is_dir() else 0
    if all(path.is_file() for path in required) and image_count >= 400 and not force:
        print("HaGRID pilot files already exist; skipping preparation.")
        return
    if not force and (any(path.exists() for path in required) or image_count):
        raise RuntimeError(
            "Partial HaGRID pilot outputs already exist. Inspect them, or use --force "
            "to regenerate the prepared sample."
        )

    sys.path.insert(0, str(ROOT / "src"))
    from src.gesture_recognition.prepare_hagrid import prepare

    prepare(
        archive,
        raw_dir,
        processed_dir,
        per_class=50,
        seed=42,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--assets",
        choices=("camera", "hagrid", "all"),
        required=True,
        help="camera downloads the hand model; hagrid downloads and prepares the 400-image pilot; all does both",
    )
    parser.add_argument(
        "--download-only",
        action="store_true",
        help="download the HaGRID archive without extracting/preparing the pilot data",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace a download with a bad checksum or regenerate existing HaGRID pilot files",
    )
    parser.add_argument("--dry-run", action="store_true", help="show URLs and paths without network or file changes")
    args = parser.parse_args()

    want_camera = args.assets in ("camera", "all")
    want_hagrid = args.assets in ("hagrid", "all")
    if args.download_only and not want_hagrid:
        parser.error("--download-only applies only when --assets is hagrid or all")

    if args.dry_run:
        if want_camera:
            print(f"CAMERA  {HAND_MODEL_URL}\n        -> {HAND_MODEL_PATH} (~8 MB; SHA-256 verified)")
        if want_hagrid:
            print(f"HAGRID  {HAGRID_URL}\n        -> {HAGRID_PATH} (~1.01 GB; SHA-256 verified)")
            if not args.download_only:
                print("        then prepare 400 images under data/raw/hagrid_pilot/ and metadata under data/processed/hagrid_pilot/")
        print("NIMBLE assets are not downloaded automatically; use the official project instructions and place them in NIMBLE_model/assets/.")
        return 0

    if want_camera:
        download_verified(HAND_MODEL_URL, HAND_MODEL_PATH, HAND_MODEL_SHA256, args.force)
    if want_hagrid:
        archive = download_verified(
            HAGRID_URL,
            HAGRID_PATH,
            HAGRID_SHA256,
            args.force,
        )
        if not args.download_only:
            prepare_hagrid(archive, args.force)

    print("NIMBLE assets are separate external files and were not downloaded. See the member C instructions.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
