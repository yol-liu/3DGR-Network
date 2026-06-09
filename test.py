import torch
import subprocess

# 1. PyTorch内置的CUDA版本（编译时绑定的版本）
print(f"PyTorch编译时的CUDA版本：{torch.version.cuda}")
# 2. PyTorch是否检测到CUDA
print(f"PyTorch CUDA可用：{torch.cuda.is_available()}")
# 3. 系统CUDA版本（nvcc --version）
try:
    nvcc_version = subprocess.check_output(["nvcc", "--version"]).decode()
    print(f"系统CUDA版本：{nvcc_version.split('release ')[1].split(',')[0]}")
except:
    print("无法获取系统CUDA版本（nvcc不在PATH中）")
# 4. cuDNN版本
print(f"cuDNN版本：{torch.backends.cudnn.version() if torch.cuda.is_available() else 'N/A'}")




import traceback

# 模拟你的样本形状：[80,512,512,3] → 转为通道优先[3,80,512,512]
def create_sample():
    return torch.randn(3, 80, 512, 512).contiguous().cuda()

# 测试批量拼接（模拟DataLoader的核心操作）
def test_batch_stack(batch_size):
    print(f"\n测试batch_size={batch_size}...")
    try:
        # 创建batch_size个样本
        samples = [create_sample() for _ in range(batch_size)]
        # 批量拼接（DataLoader的核心操作）
        batch = torch.stack(samples, dim=0)
        print(f"拼接成功，batch.shape={batch.shape}")
        print(f"显存占用：{batch.element_size() * batch.numel() / 1024/1024/1024:.2f}GB")
        del samples, batch
        torch.cuda.empty_cache()
        return True
    except Exception as e:
        print(f"拼接失败：{type(e).__name__}: {e}")
        traceback.print_exc()
        return False

# 主测试逻辑
if __name__ == "__main__":
    # 启用CUDA同步（暴露异步错误）
    # os.environ['CUDA_LAUNCH_BLOCKING'] = '1'
    # 打印版本信息
    print(f"PyTorch版本：{torch.__version__}")
    print(f"CUDA版本（PyTorch）：{torch.version.cuda}")
    print(f"GPU名称：{torch.cuda.get_device_name(0)}")
    
    # 测试batch_size=1和>1
    test_batch_stack(1)
    test_batch_stack(2)
    test_batch_stack(4)


import torch

# 1. 基础验证
print(f"CUDA可用：{torch.cuda.is_available()}")
print(f"PyTorch绑定的CUDA版本：{torch.version.cuda}")

# 2. 测试CUDA张量操作（核心）
try:
    x = torch.randn(10).cuda()
    print(f"CUDA张量创建成功：{x}")
    # 测试批量拼接（你的核心场景）
    batch = torch.stack([x, x], dim=0)
    print(f"批量拼接成功：{batch.shape}")
except Exception as e:
    print(f"CUDA操作失败：{e}")
