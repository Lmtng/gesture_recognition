"""Fit NIMBLE pose parameters to a MediaPipe 21-point JSON sample.

Run from the NIMBLE_model directory with the project's nimble Conda environment:
    python fit_from_landmarks.py ..\data\processed\c_sample\landmarks.json c_hand_01
"""

import argparse
import io
import json
import pickle
from pathlib import Path

import numpy as np
import torch

from NIMBLELayer import NIMBLELayer
from utils import batch_to_tensor_device, save_textured_nimble, batch_rodrigues


# MediaPipe 21 landmarks -> NIMBLE's 25 kinematic joints.
# NIMBLE has one extra metacarpal-base joint on each non-thumb finger;
# those four joints are inside the palm and have no direct MediaPipe match.
MP_TO_NIMBLE = [
    0,                         # wrist
    1, 2, 3, 4,                # thumb
    6, 7, 8, 9,                # index: skip NIMBLE joint 5 (metacarpal base)
    11, 12, 13, 14,             # middle: skip 10
    16, 17, 18, 19,             # ring: skip 15
    21, 22, 23, 24,             # pinky: skip 20
]


def load_dict(path, device):
    # The released NIMBLE pickle may contain CUDA tensors. Remap storages to CPU
    # when this environment has no CUDA device (same workaround as the local demo).
    if not torch.cuda.is_available():
        torch.storage._load_from_bytes = lambda b: torch.load(
            io.BytesIO(b), map_location="cpu", weights_only=False
        )
    with open(path, "rb") as f:
        data = pickle.load(f)

    def to_cpu(value):
        if isinstance(value, torch.Tensor):
            return value.cpu()
        if isinstance(value, dict):
            return {k: to_cpu(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(to_cpu(v) for v in value)
        return value

    return batch_to_tensor_device(to_cpu(data), device)


def rotmat(rotvec):
    return batch_rodrigues(rotvec.reshape(1, 3)).reshape(3, 3)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("landmarks_json", type=Path)
    parser.add_argument("sample_id", help="Top-level key in landmarks.json, e.g. c_hand_01")
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--output", type=Path, default=Path("output/c_sample_fit"))
    parser.add_argument(
        "--freeze-pose", action="store_true",
        help="Keep all 30 pose coefficients at zero; fit only global rotation, scale, and translation.",
    )
    parser.add_argument("--tag", help="Output filename prefix; defaults to c_hand_before or c_hand_fit.")
    args = parser.parse_args()
    tag = args.tag or ("c_hand_before" if args.freeze_pose else "c_hand_fit")

    with args.landmarks_json.open("r", encoding="utf-8") as f:
        all_samples = json.load(f)
    sample = all_samples[args.sample_id]
    if not sample.get("hands"):
        raise ValueError(f"No detected hand in sample {args.sample_id!r}")
    hand = sample["hands"][0]
    landmarks = hand["landmarks"]
    if len(landmarks) != 21:
        raise ValueError(f"Expected 21 MediaPipe landmarks, got {len(landmarks)}")

    width, height = int(sample["width"]), int(sample["height"])
    # Centered image coordinates, measured in units of the image's longer side.
    target_np = np.array([
        [p["x"] * width / max(width, height) - width / (2 * max(width, height)),
         height / (2 * max(width, height)) - p["y"] * height / max(width, height)]
        for p in landmarks
    ], dtype=np.float32)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(__file__).resolve().parent
    pm_dict = load_dict(root / "assets" / "NIMBLE_DICT_9137.pkl", device)
    tex_dict = load_dict(root / "assets" / "NIMBLE_TEX_DICT.pkl", device)
    nlayer = NIMBLELayer(pm_dict, tex_dict, device, use_pose_pca=True,
                         pose_ncomp=30, shape_ncomp=20)
    target = torch.tensor(target_np, device=device)
    joint_ids = torch.tensor(MP_TO_NIMBLE, dtype=torch.long, device=device)
    shape = torch.zeros((1, 20), device=device)
    tex = torch.zeros((1, 10), device=device)

    # The NIMBLE template's fingers extend roughly along -Y; a half-turn around X
    # is a useful first guess for a palm photo with fingertips toward image top.
    starts = [
        [np.pi, 0.0, 0.0],
        [np.pi / 2, 0.0, 0.0],
        [-np.pi / 2, 0.0, 0.0],
    ]
    best = None
    for start_index, start_rot in enumerate(starts):
        if args.freeze_pose:
            pose = torch.zeros((1, 30), device=device)
        else:
            pose = torch.nn.Parameter(torch.zeros((1, 30), device=device))
        rot = torch.nn.Parameter(torch.tensor([start_rot], dtype=torch.float32, device=device))
        log_scale = torch.nn.Parameter(torch.zeros(1, device=device))
        trans = torch.nn.Parameter(torch.zeros(2, device=device))

        with torch.no_grad():
            initial_pose = nlayer.generate_full_pose(pose, normalized=True, with_root=False).view(1, 20, 3)
            shaped, base_joints = nlayer.generate_hand_shape(shape, normalized=True)
            _, base_joints = nlayer.forward_full(shaped, initial_pose, None, base_joints, nlayer.sw, nlayer.pbs)
            base = (base_joints[0, joint_ids] @ rotmat(rot).T)[:, :2]
            base_centered = base - base.mean(0)
            target_centered = target - target.mean(0)
            scale0 = (base_centered * target_centered).sum() / base_centered.square().sum().clamp_min(1e-8)
            scale0 = scale0.clamp(0.005, 0.1)
            log_scale.copy_(scale0.log())
            trans.copy_(target.mean(0) - scale0 * base.mean(0))

        parameter_groups = [
            {"params": [rot], "lr": 0.015},
            {"params": [log_scale], "lr": 0.01},
            {"params": [trans], "lr": 0.01},
        ]
        if not args.freeze_pose:
            parameter_groups.insert(0, {"params": [pose], "lr": 0.02})
        optimizer = torch.optim.Adam(parameter_groups)
        for _ in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            full_pose = nlayer.generate_full_pose(pose, normalized=True, with_root=False).view(1, 20, 3)
            shaped, rest_joints = nlayer.generate_hand_shape(shape, normalized=True)
            _, joints = nlayer.forward_full(shaped, full_pose, None, rest_joints, nlayer.sw, nlayer.pbs)
            r = rotmat(rot)
            pred = (joints[0, joint_ids] @ r.T)[:, :2] * log_scale.exp() + trans
            reprojection = torch.nn.functional.smooth_l1_loss(pred, target, beta=0.01)
            prior = pose.square().mean() if not args.freeze_pose else 0.0
            loss = reprojection + 0.002 * prior
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            full_pose = nlayer.generate_full_pose(pose, normalized=True, with_root=False).view(1, 20, 3)
            shaped, rest_joints = nlayer.generate_hand_shape(shape, normalized=True)
            _, joints = nlayer.forward_full(shaped, full_pose, None, rest_joints, nlayer.sw, nlayer.pbs)
            r = rotmat(rot)
            pred = (joints[0, joint_ids] @ r.T)[:, :2] * log_scale.exp() + trans
            rmse = torch.sqrt((pred - target).square().sum(-1).mean()).item()
            candidate = (rmse, pose.detach().clone(), rot.detach().clone(),
                         log_scale.detach().clone(), trans.detach().clone(), pred.detach().clone())
            print(f"start {start_index + 1}/{len(starts)}: landmark RMSE={rmse * max(width, height):.1f}px")
            if best is None or rmse < best[0]:
                best = candidate

    rmse, pose, rot, log_scale, trans, pred = best
    # Generate the final textured mesh with the fitted articulation.
    with torch.no_grad():
        skin, _, _, joints, tex_img = nlayer(pose, shape, tex, handle_collision=False)
        r = rotmat(rot)
        cam_v = skin[0] @ r.T
        scale = log_scale.exp()
        # Blender front view uses X horizontally and Z vertically; image Y points down.
        out_v = torch.stack([
            cam_v[:, 0] * scale + trans[0],
            cam_v[:, 2] * scale,
            cam_v[:, 1] * scale + trans[1],
        ], dim=1)
        out_v_np = out_v.cpu().numpy()
        tex_np = tex_img[0].cpu().numpy()
        cam_joints = joints[0] @ r.T
        fitted_joints = torch.stack([
            cam_joints[:, 0] * scale + trans[0],
            cam_joints[:, 2] * scale,
            cam_joints[:, 1] * scale + trans[1],
        ], dim=1).cpu().numpy()

    args.output.mkdir(parents=True, exist_ok=True)
    obj_stub = args.output / f"{tag}.obj"
    save_textured_nimble(str(obj_stub), out_v_np, tex_np)
    np.savetxt(args.output / f"{tag}_joints.xyz", fitted_joints, fmt="%.7f")

    pred_px = pred.cpu().numpy() * max(width, height)
    target_px = target.cpu().numpy() * max(width, height)
    errors = np.linalg.norm(pred_px - target_px, axis=1)
    mean_error_px = float(errors.mean())
    rmse_px = float(np.sqrt(np.mean(errors ** 2)))
    with (args.output / f"{tag}_landmarks.csv").open("w", encoding="utf-8-sig") as f:
        f.write("mediapipe_id,nimble_joint_id,target_x_px,target_y_px,pred_x_px,pred_y_px,error_px\n")
        for i, (joint_id, tgt, fitted, error) in enumerate(zip(MP_TO_NIMBLE, target_px, pred_px, errors)):
            f.write(f"{i},{joint_id},{tgt[0] + width / 2:.2f},{height / 2 - tgt[1]:.2f},"
                    f"{fitted[0] + width / 2:.2f},{height / 2 - fitted[1]:.2f},{error:.2f}\n")

    report = {
        "sample_id": args.sample_id,
        "handedness": hand.get("mediapipe_handedness"),
        "image_size": [width, height],
        "fit_mode": "global_alignment_only_zero_pose" if args.freeze_pose else "pose_and_global_alignment",
        "landmark_mean_error_px": mean_error_px,
        "landmark_rmse_px": rmse_px,
        "pose_param": pose[0].cpu().tolist(),
        "camera_rotation_axis_angle_rad": rot[0].cpu().tolist(),
        "image_scale": float(scale.cpu()),
        "image_translation_centered": trans.cpu().tolist(),
        "mediapipe_to_nimble_joint_ids": MP_TO_NIMBLE,
        "note": "Single-view 2D fitting; depth is not uniquely determined from one image.",
    }
    (args.output / f"{tag}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved mesh: {args.output / f'{tag}_skin.obj'}")
    print(f"Landmark mean error: {mean_error_px:.2f}px; RMSE: {rmse_px:.2f}px")


if __name__ == "__main__":
    main()
