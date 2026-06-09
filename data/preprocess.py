import SimpleITK as sitk
import numpy as np
import os


def mhd_raw_to_npz(mhd_file_path, npz_output_path=None):
    """
    将.mhd/.raw文件转换为.npz文件

    参数:
        mhd_file_path: .mhd文件路径
        npz_output_path: 输出的.npz文件路径（可选）
    """
    # 读取文件
    image = sitk.ReadImage(mhd_file_path)

    # 转换为numpy数组
    image_array = sitk.GetArrayFromImage(image)  # 形状: (depth, height, width)

    # 获取元数据
    origin = image.GetOrigin()  # 原点坐标 (x,y,z)
    spacing = image.GetSpacing()  # 像素间距 (dx,dy,dz)
    direction = image.GetDirection()  # 方向矩阵

    # 如果没有指定输出路径，自动生成
    if npz_output_path is None:
        base_name = os.path.splitext(mhd_file_path)[0]
        npz_output_path = f"{base_name}.npz"

    # 保存为npz文件
    np.savez_compressed(
        npz_output_path,
        image=image_array,
        origin=origin,
        spacing=spacing,
        direction=direction,
        metadata={
            'original_file': mhd_file_path,
            'shape': image_array.shape,
            'dtype': str(image_array.dtype)
        }
    )

    print(f"转换完成: {mhd_file_path} -> {npz_output_path}")
    print(f"数据形状: {image_array.shape}")
    print(f"数据范围: {image_array.min():.2f} ~ {image_array.max():.2f}")

    return image_array


# 使用示例
if __name__ == "__main__":
    mhd_file = "1.3.6.1.4.1.14519.5.2.1.6279.6001.294188507421106424248264912111.mhd"  # 你的.mhd文件路径
    image_data = mhd_raw_to_npz(mhd_file, "patient001.npz")