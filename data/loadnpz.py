import os
import numpy as np
import pydicom
from tqdm import tqdm  # 可选，用于进度条，安装：pip install tqdm

def ima_to_npz(ima_dir, output_npz_path, sort_files=True):
    """
    将AAPM数据集的多个.ima文件批量转换为npz格式
    Args:
        ima_dir (str): 存放ima文件的目录路径（仅包含ima/IMA文件）
        output_npz_path (str): 输出的npz文件路径（如：aapm_data.npz）
        sort_files (bool): 是否按文件名排序（AAPM切片建议排序，保证序列正确）
    Returns:
        None: 直接保存npz文件到指定路径
    """
    # 1. 校验输入目录是否存在
    if not os.path.exists(ima_dir):
        raise FileNotFoundError(f"IMA文件目录不存在：{ima_dir}")
    
    # 2. 筛选目录下所有.ima/IMA文件
    ima_files = []
    for file in os.listdir(ima_dir):
        if file.lower().endswith('.ima'):  # 兼容大小写（.ima/.IMA）
            ima_files.append(os.path.join(ima_dir, file))
    
    # 3. 校验是否找到IMA文件
    if len(ima_files) == 0:
        raise ValueError(f"在目录 {ima_dir} 中未找到任何.ima/IMA文件")
    
    # 4. 按文件名排序（AAPM CT切片按名称排序保证空间序列正确）
    if sort_files:
        ima_files.sort()  # 默认按文件名升序，适配AAPM切片命名规则
    
    # 5. 批量读取IMA文件，提取像素数据
    ima_data_dict = {}  # 存储{文件名: 影像数组}，方便后续索引
    ima_3d_array = []   # 存储按顺序拼接的3D数组（AAPM CT体数据）
    print(f"开始读取 {len(ima_files)} 个IMA文件...")
    
    for file_path in tqdm(ima_files, desc="读取IMA文件"):
        try:
            # 读取DICOM格式的IMA文件
            dicom_data = pydicom.dcmread(file_path, force=True)
            # 提取像素数组（AAPM CT影像的核心数据，uint16类型）
            pixel_array = dicom_data.pixel_array.astype(np.float32)  # 转float32方便后续处理
            
            # 存储到字典（键为文件名，值为2D切片数组）
            file_name = os.path.basename(file_path)
            ima_data_dict[file_name] = pixel_array
            # 添加到3D数组列表
            ima_3d_array.append(pixel_array)
        
        except Exception as e:
            print(f"\n警告：读取文件 {file_path} 失败，跳过该文件。错误信息：{str(e)}")
            continue
    
    # 6. 校验是否成功读取数据
    if len(ima_data_dict) == 0:
        raise RuntimeError("所有IMA文件读取失败，请检查文件格式是否为DICOM兼容的IMA")
    
    # 7. 拼接为3D数组（AAPM CT体数据，shape=(切片数, 高, 宽)）
    ima_3d_array = np.stack(ima_3d_array, axis=0)
    
    # 8. 保存为npz文件（支持多数组存储：3D体数据 + 单个切片字典）
    np.savez(
        output_npz_path,
        aapm_3d_ct=ima_3d_array,  # 3D CT体数据（核心）
        slice_dict=ima_data_dict  # 单个切片的字典（可选，方便索引单个切片）
    )
    
    print(f"\n转换完成！")
    print(f"- 输出NPZ文件路径：{output_npz_path}")
    print(f"- 3D CT体数据形状：{ima_3d_array.shape} (切片数, 高度, 宽度)")
    print(f"- 成功读取的切片数：{len(ima_data_dict)}")

# ===================== 核心配置（修改为你的路径） =====================
if __name__ == "__main__":
    # 配置1：你的AAPM IMA文件所在目录（替换为实际路径）
    INPUT_IMA_DIR = "D:/pythonProject/pyct/LCE/Mayo/L067"
    # 配置2：输出的NPZ文件路径（替换为实际路径）
    OUTPUT_NPZ_PATH = "D:/pythonProject/pyct/LCE/Mayo/loaddata/AAPM_L067.npz"
    
    # 执行转换
    try:
        ima_to_npz(ima_dir=INPUT_IMA_DIR, output_npz_path=OUTPUT_NPZ_PATH)
    except Exception as e:
        print(f"转换失败：{str(e)}")