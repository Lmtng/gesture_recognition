"""Create a reproducible before/after 2D landmark projection comparison."""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np


CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
]


def load_csv(path):
    with Path(path).open("r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    rows.sort(key=lambda row: int(row["mediapipe_id"]))
    if len(rows) != 21 or [int(row["mediapipe_id"]) for row in rows] != list(range(21)):
        raise ValueError(f"{path} must contain exactly MediaPipe IDs 0 through 20")
    target = np.array([[float(r["target_x_px"]), float(r["target_y_px"])] for r in rows])
    predicted = np.array([[float(r["pred_x_px"]), float(r["pred_y_px"])] for r in rows])
    errors = np.linalg.norm(predicted - target, axis=1)
    return rows, target, predicted, errors


def draw_panel(image, title, target, predicted, mean_px, rmse_px, panel_width):
    height, width = image.shape[:2]
    scale = panel_width / width
    resized = cv2.resize(image, (panel_width, int(round(height * scale))), interpolation=cv2.INTER_AREA)
    header_h = 86
    panel = np.zeros((header_h + resized.shape[0], panel_width, 3), dtype=np.uint8)
    panel[:] = (34, 38, 44)
    panel[header_h:] = resized
    cv2.putText(panel, title, (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.64, (245, 245, 245), 2, cv2.LINE_AA)
    cv2.putText(panel, f"Mean error {mean_px:.2f}px   RMSE {rmse_px:.2f}px", (16, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (220, 225, 230), 1, cv2.LINE_AA)

    target_xy = np.rint(target * scale).astype(int)
    predicted_xy = np.rint(predicted * scale).astype(int)
    target_xy[:, 1] += header_h
    predicted_xy[:, 1] += header_h

    # Observed skeleton (green), model projection (blue), and point residuals (yellow).
    for a, b in CONNECTIONS:
        cv2.line(panel, tuple(target_xy[a]), tuple(target_xy[b]), (40, 220, 80), 2, cv2.LINE_AA)
        cv2.line(panel, tuple(predicted_xy[a]), tuple(predicted_xy[b]), (255, 130, 30), 2, cv2.LINE_AA)
    for gt, pr in zip(target_xy, predicted_xy):
        cv2.line(panel, tuple(gt), tuple(pr), (0, 220, 255), 1, cv2.LINE_AA)
        cv2.circle(panel, tuple(gt), 5, (40, 255, 90), -1, cv2.LINE_AA)
        cv2.circle(panel, tuple(pr), 5, (255, 120, 20), -1, cv2.LINE_AA)

    # Compact legend on the header.
    legend_y = 78
    cv2.circle(panel, (20, legend_y), 5, (40, 255, 90), -1, cv2.LINE_AA)
    cv2.putText(panel, "observed", (31, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.circle(panel, (112, legend_y), 5, (255, 120, 20), -1, cv2.LINE_AA)
    cv2.putText(panel, "NIMBLE projection", (123, legend_y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (230, 230, 230), 1, cv2.LINE_AA)
    return panel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, default=Path("../data/raw/c_samples/c_hand_01.jpg"))
    parser.add_argument("--before-csv", type=Path, default=Path("output/c_sample_before/c_hand_before_landmarks.csv"))
    parser.add_argument("--after-csv", type=Path, default=Path("output/c_sample_fit/c_hand_fit_landmarks.csv"))
    parser.add_argument("--output", type=Path, default=Path("../docs/三维手模型与单图姿态拟合/关键点投影前后对照.png"))
    parser.add_argument("--metrics", type=Path, default=Path("output/c_sample_comparison/c_hand_comparison_metrics.json"))
    args = parser.parse_args()

    before_rows, before_target, before_pred, before_errors = load_csv(args.before_csv)
    after_rows, after_target, after_pred, after_errors = load_csv(args.after_csv)
    if not np.allclose(before_target, after_target, atol=0.02):
        raise ValueError("Before and after CSVs do not use the same target landmarks")
    if [r["nimble_joint_id"] for r in before_rows] != [r["nimble_joint_id"] for r in after_rows]:
        raise ValueError("Before and after CSVs use different NIMBLE joint mappings")

    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Cannot read input image: {args.image}")
    before_mean, before_rmse = float(before_errors.mean()), float(np.sqrt(np.mean(before_errors ** 2)))
    after_mean, after_rmse = float(after_errors.mean()), float(np.sqrt(np.mean(after_errors ** 2)))

    panel_width = 960
    before_panel = draw_panel(image, "Before: zero pose; global alignment only", before_target,
                              before_pred, before_mean, before_rmse, panel_width)
    after_panel = draw_panel(image, "After: NIMBLE pose fitting", after_target,
                             after_pred, after_mean, after_rmse, panel_width)
    gap = np.full((before_panel.shape[0], 12, 3), 255, dtype=np.uint8)
    comparison = np.hstack([before_panel, gap, after_panel])

    args.output.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", comparison)
    if not success:
        raise OSError(f"Could not write comparison image: {args.output}")
    args.output.write_bytes(encoded.tobytes())
    args.metrics.parent.mkdir(parents=True, exist_ok=True)
    metrics = {
        "image": str(args.image),
        "valid_landmarks": len(before_errors),
        "before": {"mean_error_px": before_mean, "rmse_px": before_rmse,
                   "definition": "pose coefficients fixed at zero; global rotation, scale, and translation optimized"},
        "after": {"mean_error_px": after_mean, "rmse_px": after_rmse,
                  "definition": "pose coefficients and global rotation, scale, and translation optimized"},
        "mean_error_reduction_px": before_mean - after_mean,
        "mean_error_reduction_percent": 100.0 * (before_mean - after_mean) / before_mean if before_mean else None,
        "same_target_points_and_mapping": True,
    }
    args.metrics.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(f"Saved comparison image: {args.output}")


if __name__ == "__main__":
    main()
