"""
datasets/ — LUNA16 CT 重建数据加载包。

主要模块:
  - luna16_io.py: MHD/NPZ 读写与预处理
  - ct_recon_dataset.py: 预计算 .pt 的 Dataset / collate

被调用方:
  - train_predictor.py、infer_ct_recon.py、scripts/precompute_projections.py、
    scripts/prepare_luna16.py（按需 import 子模块）
"""
