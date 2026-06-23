"""Save sparse 3D Gaussian centers: point cloud data + interactive HTML."""

import json
import numpy as np


def _to_numpy(x):
    return x.detach().float().cpu().numpy()


class EpochGaussianVisSaver:
    """每个 epoch 仅保存前 max_per_epoch 个点云 (.npz) 与 HTML。"""

    def __init__(self, max_per_epoch=10):
        self.max_per_epoch = int(max_per_epoch)
        self._epoch = None
        self._saved = 0

    def reset_epoch(self, epoch):
        if self._epoch != epoch:
            self._epoch = epoch
            self._saved = 0

    def can_save(self):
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
        """若未超过本 epoch 配额则保存，否则跳过。"""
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
    """Return Gaussian center positions in voxel coordinates (z, y, x)."""
    D, H, W = img_size
    xyz = _to_numpy(pred['xyz']).reshape(-1, 3)
    return (xyz * np.array([D, H, W], dtype=np.float32)).astype(np.float32)


def _subsample_points(points, max_points, seed=0):
    pts = np.asarray(points, dtype=np.float32)
    if len(pts) <= max_points:
        return pts
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(pts), max_points, replace=False)
    return pts[idx]


def save_gaussian_3d_html(points, save_path, title='', max_points=50000):
    """
    Save an interactive rotatable 3D scatter plot as standalone HTML.

    Uses Plotly via CDN; no extra Python packages required.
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
    Save Gaussian center positions as compressed 3D point cloud (.npz).

    Only xyz positions are stored in voxel coordinates (z, y, x).
    Size, shape, rotation, and intensity are omitted.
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
    """Save Gaussian centers as point cloud (.npz) and optional interactive 3D HTML."""
    points = save_gaussian_pointcloud(pred, img_size, data_path)
    if html_path is not None:
        save_gaussian_3d_html(points, html_path, title=title, max_points=max_points)
    return points


def load_gaussian_pointcloud(save_path):
    """Load point cloud saved by save_gaussian_pointcloud."""
    data = np.load(save_path)
    return data['points']


def make_wandb_pointcloud(points, max_points=8192):
    """Build a wandb Object3D point cloud (positions only, uniform display)."""
    import wandb

    pts = _subsample_points(points, max_points)
    return wandb.Object3D(pts)
