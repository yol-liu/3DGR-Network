import os
import re
import numpy as np
import torch
import torch.nn.functional as F


MET_TYPE_MAP = {
    'MET_CHAR': np.int8,
    'MET_UCHAR': np.uint8,
    'MET_SHORT': np.int16,
    'MET_USHORT': np.uint16,
    'MET_INT': np.int32,
    'MET_UINT': np.uint32,
    'MET_FLOAT': np.float32,
    'MET_DOUBLE': np.float64,
}


def parse_mhd(mhd_path):
    meta = {}
    with open(mhd_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.split('=', 1)
            meta[key.strip()] = value.strip()
    return meta


def load_mhd_volume(mhd_path):
    """Load LUNA16 .mhd/.raw volume as float32 array [Z, Y, X]."""
    meta = parse_mhd(mhd_path)
    dims = [int(x) for x in meta['DimSize'].split()]
    nx, ny, nz = dims
    element_type = meta['ElementType']
    if element_type not in MET_TYPE_MAP:
        raise ValueError(f'Unsupported ElementType {element_type} in {mhd_path}')
    dtype = MET_TYPE_MAP[element_type]

    raw_name = meta['ElementDataFile']
    raw_path = raw_name if os.path.isabs(raw_name) else os.path.join(os.path.dirname(mhd_path), raw_name)
    arr = np.fromfile(raw_path, dtype=dtype)
    expected = nx * ny * nz
    if arr.size != expected:
        raise ValueError(f'Raw size mismatch for {mhd_path}: {arr.size} vs {expected}')

    volume = arr.reshape((nz, ny, nx)).astype(np.float32)
    return volume, meta


def extract_center_slices(volume, num_slices):
    """Extract center `num_slices` along Z. Pad if volume is shorter."""
    z = volume.shape[0]
    if z >= num_slices:
        start = (z - num_slices) // 2
        return volume[start:start + num_slices]
    pad_before = (num_slices - z) // 2
    pad_after = num_slices - z - pad_before
    return np.pad(volume, ((pad_before, pad_after), (0, 0), (0, 0)), mode='edge')


def normalize_hu(volume, hu_min=-1000.0, hu_max=400.0):
    volume = np.clip(volume, hu_min, hu_max)
    return (volume - hu_min) / (hu_max - hu_min + 1e-8)


def resize_xy(volume, out_h, out_w):
    """volume [Z, Y, X] -> [Z, out_h, out_w]"""
    t = torch.tensor(volume, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(volume.shape[0], out_h, out_w), mode='trilinear', align_corners=False)
    return t.squeeze(0).squeeze(0).numpy()


def preprocess_luna16_volume(volume, img_size, num_slices=None, hu_min=-1000.0, hu_max=400.0):
    """
    Full preprocessing: center crop Z, resize XY, normalize HU.

    Args:
        volume: [Z, Y, X] raw HU
        img_size: [D, H, W] = [z, y, x]
    Returns:
        np.ndarray [D, H, W] in [0, 1], layout [z, y, x]
    """
    img_size = tuple(img_size)
    d, h, w = img_size
    use_slices = num_slices if num_slices is not None else d
    cropped = extract_center_slices(volume, use_slices)
    if cropped.shape[0] != d:
        cropped = extract_center_slices(cropped, d)
    resized = resize_xy(cropped, h, w)
    return normalize_hu(resized, hu_min, hu_max)


def load_preprocessed_npz(npz_path, img_size=None):
    """
    Load npz prepared by prepare_luna16.py -> torch volume [1, z, y, x, 1].

    Also supports legacy AAPM aapm_3d_ct npz with on-the-fly crop/resize.
    """
    data = np.load(npz_path)
    if 'ct_volume' in data:
        image = data['ct_volume'].astype(np.float32)
    elif 'aapm_3d_ct' in data:
        image = data['aapm_3d_ct'].astype(np.float32)
        if img_size is None:
            raise ValueError('img_size required for aapm_3d_ct npz')
        center_idx = int(image.shape[0] / 2)
        num_slice = int(img_size[0] / 2)
        image = image[center_idx - num_slice:center_idx + num_slice]
        if image.shape[1] != image.shape[2]:
            pad = int((image.shape[1] - image.shape[2]) / 2)
            zpad = np.zeros([image.shape[0], image.shape[1], pad], dtype=np.float32)
            image = np.concatenate([zpad, image, zpad], axis=-1)
        t = torch.tensor(image, dtype=torch.float32).unsqueeze(0)
        t = F.interpolate(t, size=(img_size[1], img_size[2]), mode='bilinear', align_corners=False)
        image = (t / (t.max() + 1e-8)).squeeze(0).numpy()
    else:
        raise KeyError(f'No ct_volume/aapm_3d_ct in {npz_path}')

    if img_size is not None and tuple(image.shape) != tuple(img_size):
        t = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        d, h, w = img_size
        t = F.interpolate(t, size=(d, h, w), mode='trilinear', align_corners=False)
        image = t.squeeze(0).squeeze(0).numpy()

    volume = torch.tensor(image, dtype=torch.float32).unsqueeze(0).unsqueeze(-1)
    return volume


def list_luna16_cases(luna_root):
    """Return list of dicts {id, mhd_path, subset} for all subsets."""
    cases = []
    for subset in range(10):
        subset_dir = os.path.join(luna_root, f'subset{subset}')
        if not os.path.isdir(subset_dir):
            continue
        for fn in sorted(os.listdir(subset_dir)):
            if not fn.endswith('.mhd'):
                continue
            case_id = os.path.splitext(fn)[0]
            cases.append({
                'id': case_id,
                'mhd_path': os.path.join(subset_dir, fn),
                'subset': f'subset{subset}',
            })
    return cases


def subset_split_name(subset_name):
    m = re.match(r'subset(\d+)', subset_name)
    if not m:
        raise ValueError(subset_name)
    return int(m.group(1))
