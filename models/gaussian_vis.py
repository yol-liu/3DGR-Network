"""稀疏 3D 高斯中心可视化：点云数据导出与交互式 HTML。"""

import json
import numpy as np


def _to_numpy(x):
    """将 PyTorch 张量转为 CPU float32 NumPy 数组。

    Args:
        x: 任意 PyTorch 张量。

    Returns:
        ndarray: ``detach().float().cpu().numpy()`` 结果。
    """
    return x.detach().float().cpu().numpy()


class EpochGaussianVisSaver:
    """每个 epoch 仅保存前 max_per_epoch 个点云 (.npz) 与 HTML。"""

    def __init__(self, max_per_epoch=10):
        """初始化 epoch 级保存配额计数器。

        Args:
            max_per_epoch: 每个 epoch 最多保存的可视化次数。
        """
        self.max_per_epoch = int(max_per_epoch)
        self._epoch = None
        self._saved = 0

    def reset_epoch(self, epoch):
        """切换 epoch 时重置已保存计数。

        Args:
            epoch: 当前 epoch 编号。
        """
        if self._epoch != epoch:
            self._epoch = epoch
            self._saved = 0

    def can_save(self):
        """检查本 epoch 是否尚未达到保存上限。

        Returns:
            bool: 可保存为 ``True``。
        """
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
        """若未超过本 epoch 配额则保存点云与可选 HTML，否则跳过。

        Args:
            pred: Gaussian 预测字典，含 ``xyz`` 键。
            img_size: 体素尺寸 ``(D, H, W)``。
            data_path: ``.npz`` 点云保存路径。
            html_path: 可选交互式 HTML 路径；``None`` 则仅保存点云。
            title: HTML 图表标题。
            max_points: HTML 中最多显示的 subsample 点数。

        Returns:
            ndarray | None: 保存的点坐标；超配额时 ``None``。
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
    """提取高斯中心在体素坐标系下的位置 (z, y, x)。

    Args:
        pred: 预测字典，``pred['xyz']`` 为归一化坐标 ``[N, 3]``。
        img_size: 体素尺寸 ``(D, H, W)``。

    Returns:
        ndarray: 体素坐标 ``[N, 3]``，float32。
    """
    D, H, W = img_size
    xyz = _to_numpy(pred['xyz']).reshape(-1, 3)
    return (xyz * np.array([D, H, W], dtype=np.float32)).astype(np.float32)


def _subsample_points(points, max_points, seed=0):
    """随机下采样点云至指定上限。

    Args:
        points: 点坐标 ``[N, 3]``。
        max_points: 最大保留点数。
        seed: 随机种子。

    Returns:
        ndarray: 下采样后的点 ``[M, 3]``，``M <= max_points``。
    """
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) <= max_points:
        return pts
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pts), max_points, replace=False)
    return pts[idx]


def save_gaussian_3d_html(points, save_path, title='', max_points=50000):
    """保存可旋转的交互式 3D 散点图为独立 HTML（Plotly CDN，无需额外 Python 包）。

    Args:
        points: 体素坐标点 ``[N, 3]``，轴顺序 z/y/x。
        save_path: HTML 文件输出路径。
        title: 图表标题。
        max_points: 显示前的最大 subsample 点数。

    Returns:
        None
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
    """将高斯中心位置保存为压缩 3D 点云 (.npz)。

    仅存储体素坐标 (z, y, x)，不含尺度、形状、旋转与强度。

    Args:
        pred: Gaussian 预测字典。
        img_size: 体素尺寸 ``(D, H, W)``。
        save_path: ``.npz`` 输出路径。

    Returns:
        ndarray: 保存的点坐标 ``[N, 3]``。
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
    """保存高斯中心点云 (.npz) 及可选交互式 3D HTML。

    Args:
        pred: Gaussian 预测字典。
        img_size: 体素尺寸 ``(D, H, W)``。
        data_path: 点云 ``.npz`` 路径。
        html_path: 可选 HTML 路径。
        title: HTML 标题。
        max_points: HTML subsample 上限。

    Returns:
        ndarray: 点坐标 ``[N, 3]``。
    """
    points = save_gaussian_pointcloud(pred, img_size, data_path)
    if html_path is not None:
        save_gaussian_3d_html(points, html_path, title=title, max_points=max_points)
    return points


def load_gaussian_pointcloud(save_path):
    """加载 ``save_gaussian_pointcloud`` 保存的点云。

    Args:
        save_path: ``.npz`` 文件路径。

    Returns:
        ndarray: 点坐标 ``[N, 3]``。
    """
    data = np.load(save_path)
    return data['points']


def make_wandb_pointcloud(points, max_points=8192):
    """构建 wandb Object3D 点云（仅位置，统一样式）。

    Args:
        points: 点坐标 ``[N, 3]``。
        max_points: subsample 上限。

    Returns:
        wandb.Object3D: 可用于 ``wandb.log`` 的 3D 对象。
    """
    import wandb

    pts = _subsample_points(points, max_points)
    return wandb.Object3D(pts)
