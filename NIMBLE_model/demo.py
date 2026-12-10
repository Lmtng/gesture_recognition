import os
import torch
import numpy as np
from NIMBLELayer import NIMBLELayer

from utils import batch_to_tensor_device, save_textured_nimble, smooth_mesh
import pytorch3d
import pytorch3d.io
from pytorch3d.structures.meshes import Meshes

if __name__ == "__main__":
    device = torch.zeros(1).device

    pm_dict_name = r"assets/NIMBLE_DICT_9137.pkl"
    tex_dict_name = r"assets/NIMBLE_TEX_DICT.pkl"

    import io
    import torch

    # 检查并修补 PyTorch 的底层加载函数，确保在 CPU-only 环境下正确加载
    _orig_load_from_bytes = torch.storage._load_from_bytes


    def _load_from_bytes_cpu(b):
        # 强制将内部存储映射到 CPU
        return torch.load(io.BytesIO(b), map_location='cpu', weights_only=False)


    if not torch.cuda.is_available():
        torch.storage._load_from_bytes = _load_from_bytes_cpu

    import pickle


    def to_cpu(obj):
        """递归地把所有 CUDA tensor 转到 CPU"""
        if isinstance(obj, torch.Tensor):
            return obj.cpu()
        elif isinstance(obj, dict):
            return {k: to_cpu(v) for k, v in obj.items()}
        elif isinstance(obj, (list, tuple)):
            return type(obj)(to_cpu(v) for v in obj)
        return obj


    if os.path.exists(pm_dict_name):
        with open(pm_dict_name, 'rb') as f:
            pm_dict = pickle.load(f)
        pm_dict = to_cpu(pm_dict)
        pm_dict = batch_to_tensor_device(pm_dict, device)

    if os.path.exists(tex_dict_name):
        with open(tex_dict_name, 'rb') as f:
            tex_dict = pickle.load(f)
        tex_dict = to_cpu(tex_dict)
        tex_dict = batch_to_tensor_device(tex_dict, device)

    if os.path.exists(r"assets/NIMBLE_MANO_VREG.pkl"):
        with open("assets/NIMBLE_MANO_VREG.pkl", 'rb') as f:
            nimble_mano_vreg = pickle.load(f)
        nimble_mano_vreg = to_cpu(nimble_mano_vreg)
        nimble_mano_vreg = batch_to_tensor_device(nimble_mano_vreg, device)
    else:
        nimble_mano_vreg = None

    nlayer = NIMBLELayer(pm_dict, tex_dict, device, use_pose_pca=True, pose_ncomp=30, shape_ncomp=20, nimble_mano_vreg=nimble_mano_vreg)
    
    bn = 1
    pose_param = torch.rand(bn, 30) * 2 - 1
    shape_param = torch.rand(bn, 20) * 2 - 1
    tex_param = torch.rand(bn, 10) - 0.5

    skin_v, muscle_v, bone_v, bone_joints, tex_img = nlayer.forward(pose_param, shape_param, tex_param, handle_collision=True)

    skin_p3dmesh = Meshes(skin_v, nlayer.skin_f.repeat(bn, 1, 1))
    muscle_p3dmesh = Meshes(muscle_v, nlayer.muscle_f.repeat(bn, 1, 1))
    bone_p3dmesh = Meshes(bone_v, nlayer.bone_f.repeat(bn, 1, 1))
    
    skin_p3dmesh = smooth_mesh(skin_p3dmesh)
    muscle_p3dmesh = smooth_mesh(muscle_p3dmesh)
    bone_p3dmesh = smooth_mesh(bone_p3dmesh)

    skin_mano_v = nlayer.nimble_to_mano(skin_v, is_surface=True)

    tex_img = tex_img.detach().cpu().numpy()
    skin_v_smooth = skin_p3dmesh.verts_padded().detach().cpu().numpy()
    bone_joints = bone_joints.detach().cpu().numpy()
    
    output_folder = "output"
    os.makedirs(output_folder, exist_ok=True)
    for i in range(bn):
        np.savetxt("{:s}\\rand_{:d}_joints.xyz".format(output_folder,i), bone_joints[i])
        np.savetxt("{:s}\\rand_{:d}_manov.xyz".format(output_folder,i), skin_mano_v[i])

        pytorch3d.io.IO().save_mesh(bone_p3dmesh[i], "{:s}\\rand_{:d}_bone.obj".format(output_folder, i))
        pytorch3d.io.IO().save_mesh(muscle_p3dmesh[i], "{:s}\\rand_{:d}_muscle.obj".format(output_folder,i))
        save_textured_nimble("{:s}\\rand_{:d}.obj".format(output_folder, i), skin_v_smooth[i], tex_img[i])