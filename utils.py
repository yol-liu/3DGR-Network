"""训练辅助工具：配置读取、输出目录与 3D 切片可视化。"""

import os
import yaml

import torchvision.utils as vutils


def get_config(config):
    """从 YAML 文件加载配置字典。

    Args:
        config: YAML 配置文件路径。

    Returns:
        dict: 解析后的配置。
    """
    with open(config, 'r') as stream:
        return yaml.load(stream, Loader=yaml.FullLoader)


def prepare_sub_folder(output_directory):
    """创建输出目录下的 ``images`` 与 ``checkpoints`` 子目录。

    Args:
        output_directory: 实验输出根目录。

    Returns:
        tuple[str, str]: ``(checkpoint_directory, image_directory)``。
    """
    image_directory = os.path.join(output_directory, 'images')
    if not os.path.exists(image_directory):
        print('Creating directory: {}'.format(image_directory))
        os.makedirs(image_directory)
    checkpoint_directory = os.path.join(output_directory, 'checkpoints')
    if not os.path.exists(checkpoint_directory):
        print('Creating directory: {}'.format(checkpoint_directory))
        os.makedirs(checkpoint_directory)
    return checkpoint_directory, image_directory


def save_image_3d(tensor, slice_idx, file_name):
    """将 3D 体数据的若干 Z 切片拼接保存为一张图。

    Args:
        tensor: 形状 ``[bs, c, h, w, 1]`` 或兼容布局的体张量。
        slice_idx: 要可视化的 Z 向索引列表。
        file_name: 输出图像路径。
    """
    image_num = len(slice_idx)
    tensor = tensor[0, slice_idx, ...].permute(0, 3, 1, 2).cpu().data  # [c, 1, h, w]
    image_grid = vutils.make_grid(
        tensor, nrow=image_num, padding=0, normalize=True, scale_each=True,
    )
    vutils.save_image(image_grid, file_name, nrow=1)
