"""
utils.py — 训练/推理通用工具（配置、输出目录、切片可视化）。

主要功能:
  - 读取 YAML 配置
  - 创建 images / checkpoints 子目录
  - 将 3D 体按指定切片拼成网格图并保存

被调用方:
  - train_predictor.py（get_config / prepare_sub_folder / save_image_3d）
  - infer_ct_recon.py（get_config / save_image_3d）
  - scripts/precompute_projections.py（get_config）
"""

import os
import yaml

import torchvision.utils as vutils


def get_config(config):
    """
    读取 YAML 配置文件为 dict。

    Args:
        config: 配置文件路径

    调用方:
        train_predictor.main、infer_ct_recon.main、precompute_projections.load_config
    """
    with open(config, 'r') as stream:
        return yaml.load(stream, Loader=yaml.FullLoader)


def prepare_sub_folder(output_directory):
    """
    在实验输出目录下创建 images/ 与 checkpoints/（若不存在）。

    Returns:
        (checkpoint_directory, image_directory)

    调用方:
        train_predictor.main
    """
    image_directory = os.path.join(output_directory, 'images')
    if not os.path.exists(image_directory):
        print("Creating directory: {}".format(image_directory))
        os.makedirs(image_directory)
    checkpoint_directory = os.path.join(output_directory, 'checkpoints')
    if not os.path.exists(checkpoint_directory):
        print("Creating directory: {}".format(checkpoint_directory))
        os.makedirs(checkpoint_directory)
    return checkpoint_directory, image_directory


def save_image_3d(tensor, slice_idx, file_name):
    """
    将 3D 体沿指定切片索引拼成一行网格图并保存为 PNG。

    Args:
        tensor: [bs, c, h, w, 1]，通常 bs=1，c 为 z 维切片数
        slice_idx: 要可视化的切片下标列表
        file_name: 输出路径

    调用方:
        train_predictor.save_reference_val_images / validate、infer_ct_recon.main
    """
    image_num = len(slice_idx)
    tensor = tensor[0, slice_idx, ...].permute(0, 3, 1, 2).cpu().data  # [c, 1, h, w]
    image_grid = vutils.make_grid(tensor, nrow=image_num, padding=0, normalize=True, scale_each=True)
    vutils.save_image(image_grid, file_name, nrow=1)
