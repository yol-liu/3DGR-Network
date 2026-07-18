"""
3D Gaussian 中心点可视化：点云 npz 与交互式 HTML。

主要功能：
  - 从预测 Gaussian 参数提取体素坐标点云
  - 保存 .npz 点云与 Plotly 3D 散点 HTML
  - 训练时按 epoch 配额限制保存次数，并支持 wandb Object3D 上传

被调用方：
  - train_predictor.py（EpochGaussianVisSaver、make_wandb_pointcloud）
"""
import json
import numpy as np


def _to_numpy(x):
    """将 torch 张量转为 CPU float numpy。调用方: extract_gaussian_points。"""
    return x.detach().float().cpu().numpy()


class EpochGaussianVisSaver:
    """
    按 epoch 限制 Gaussian 可视化保存次数的管理器。

    主要属性:
      - max_per_epoch: 每个 epoch 最多保存样本数
      - _epoch, _saved: 当前 epoch 与已保存计数

    主要方法:
      - reset_epoch: 新 epoch 重置计数
      - can_save / save: 配额内保存点云与 HTML

    被调用方: train_predictor.main、train_one_epoch
    """

    def __init__(self, max_per_epoch=10):
        self.max_per_epoch = int(max_per_epoch)
        self._epoch = None
        self._saved = 0

    def reset_epoch(self, epoch):
        """进入新 epoch 时重置保存计数。调用方: train_one_epoch。"""
        if self._epoch != epoch:
            self._epoch = epoch
            self._saved = 0

    def can_save(self):
        """是否尚未达到本 epoch 保存上限。调用方: save、train_one_epoch。"""
        return self._saved < self.max_per_epoch

    def save(
        self,
        pred,
        img_size,
        data_path,
        html_path=None,
        title='',
        max_points=50000,
    ):
        """
        若未超过本 epoch 配额则保存点云与 HTML，否则跳过。

        调用方: train_predictor.train_one_epoch
        """
        if not self.can_save():
            return None
        points = save_gaussian_visualization(
            pred,
            img_size,
            data_path,
            html_path=html_path,
            title=title,
            max_points=max_points,
        )
        self._saved += 1
        return points


def extract_gaussian_points(pred, img_size):
    """
    将归一化 xyz 映射为体素坐标 (z, y, x)。

    调用方: save_gaussian_pointcloud、save_gaussian_visualization
    """
    D, H, W = img_size
    xyz = _to_numpy(pred['xyz']).reshape(-1, 3)
    return (xyz * np.array([D, H, W], dtype=np.float32)).astype(np.float32)


def _subsample_points(points, max_points, seed=0):
    """随机下采样点云至 max_points。调用方: save_gaussian_3d_html、make_wandb_pointcloud。"""
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) <= max_points:
        return pts
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pts), max_points, replace=False)
    return pts[idx]


def save_gaussian_3d_html(points, save_path, title='', max_points=50000):
    """
    生成交互式 3D 散点图 standalone HTML（Plotly CDN，无需额外 Python 包）。

    调用方: save_gaussian_visualization
    """
    pts = _subsample_points(points, max_points)
    z, y, x = pts[:, 0], pts[:, 1], pts[:, 2]
    D, H, W = (
        float(points[:, 0].max()) or 1.0,
        float(points[:, 1].max()) or 1.0,
        float(points[:, 2].max()) or 1.0,
    )

    display_title = title or 'Gaussian centers'
    subtitle = f'{display_title} | shown {len(pts)}/{len(points)} points'

    trace = {
        'type': 'scatter3d',
        'mode': 'markers',
        'x': x.tolist(),
        'y': y.tolist(),
        'z': z.tolist(),
        'marker': {
            'size': 1.5,
            'color': '#00ffff',
            'opacity': 0.75,
        },
        'hovertemplate': 'X=%{x:.1f}<br>Y=%{y:.1f}<br>Z=%{z:.1f}<extra></extra>',
    }
    layout = {
        'title': {'text': subtitle, 'font': {'color': '#ffffff'}},
        'paper_bgcolor': '#000000',
        'plot_bgcolor': '#000000',
        'scene': {
            'xaxis': {'title': 'X', 'range': [0, W], 'backgroundcolor': '#000000', 'color': '#ffffff', 'gridcolor': '#333333'},
            'yaxis': {'title': 'Y', 'range': [0, H], 'backgroundcolor': '#000000', 'color': '#ffffff', 'gridcolor': '#333333'},
            'zaxis': {'title': 'Z', 'range': [0, D], 'backgroundcolor': '#000000', 'color': '#ffffff', 'gridcolor': '#333333'},
            'aspectmode': 'data',
        },
        'margin': {'l': 0, 'r': 0, 't': 40, 'b': 0},
    }
    config = {
        'displayModeBar': True,
        'scrollZoom': True,
        'responsive': True,
    }

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <title>{subtitle}</title>
  <script src="https://cdn.plot.ly/plotly-2.35.2.min.js"></script>
  <style>
    html, body {{
      margin: 0;
      padding: 0;
      width: 100%;
      height: 100%;
      background: #000;
      overflow: hidden;
    }}
    #plot {{
      width: 100vw;
      height: 100vh;
    }}
  </style>
</head>
<body>
  <div id="plot"></div>
  <script>
    const data = {json.dumps([trace])};
    const layout = {json.dumps(layout)};
    const config = {json.dumps(config)};
    Plotly.newPlot('plot', data, layout, config);
  </script>
</body>
</html>
"""
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(html)


def save_gaussian_pointcloud(pred, img_size, save_path):
    """
    将 Gaussian 中心位置保存为压缩点云 .npz（仅 xyz，轴顺序 z/y/x）。

    调用方: save_gaussian_visualization
    """
    points = extract_gaussian_points(pred, img_size)
    np.savez_compressed(save_path, points=points, axis_order=np.array(['z', 'y', 'x']))
    return points


def save_gaussian_visualization(
    pred,
    img_size,
    data_path,
    html_path=None,
    title='',
    max_points=8192,
):
    """
    同时保存点云 .npz 与可选交互式 3D HTML。

    调用方: EpochGaussianVisSaver.save
    """
    points = save_gaussian_pointcloud(pred, img_size, data_path)
    if html_path is not None:
        save_gaussian_3d_html(points, html_path, title=title, max_points=max_points)
    return points


def make_wandb_pointcloud(points, max_points=8192):
    """
    构造 wandb Object3D 点云对象，用于训练日志上传。

    调用方: train_predictor.train_one_epoch（wandb.log）
    """
    import wandb

    pts = _subsample_points(points, max_points)
    return wandb.Object3D(pts)
