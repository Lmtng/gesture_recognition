"""Recreate the overlay using only a saved PNG and JSON pair."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from .drawing import draw_hand


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    args = parser.parse_args()
    data = json.loads(args.sample.read_text(encoding="utf-8"))
    source = args.sample.parent / data["image_file"]
    frame = cv2.imdecode(np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f"Cannot read {source}")
    if frame.shape[:2] != (data["height"], data["width"]):
        raise ValueError("Image dimensions differ from JSON")
    for hand in data["hands"]:
        points = hand["landmarks"]
        if [point["id"] for point in points] != list(range(21)):
            raise ValueError("Expected landmarks 0 through 20")
        draw_hand(frame, [SimpleNamespace(**point) for point in points], hand["handedness"])
    output = args.sample.with_name(args.sample.stem + "_redraw.png")
    ok, encoded = cv2.imencode(".png", frame)
    if not ok:
        raise RuntimeError("Failed to encode overlay")
    encoded.tofile(str(output))
    print(output)


if __name__ == "__main__":
    main()
