"""Dataset loading, label-free selector data, and classifier partitions."""
import warnings
from pathlib import Path

import numpy as np

from .utils import array_digest, experiment_config, sha256_file

DATASETS = ('IP', 'PaviaU', 'Salinas')
PATCH = 8


def spec(name):
    return experiment_config()['datasets'][name]


def _check_file(path, expected, strict):
    if expected is None:
        return
    got = sha256_file(path)
    if got != expected:
        message = f'{path}: SHA-256 {got} differs from the file used for the reported experiments ({expected})'
        if strict:
            raise ValueError(message)
        warnings.warn(message)


def _path(data_root, name, key):
    s = spec(name)
    return Path(data_root) / s['folder'] / s['files'][key]


def load_raw(name, data_root, strict=False):
    """Unnormalised cube (H, W, L) with the retained spectral bands."""
    s = spec(name)
    path = _path(data_root, name, 'cube')
    _check_file(path, s['sha256'].get('cube'), strict)
    if name == 'IP':
        import tifffile
        raw = tifffile.imread(path)
        if raw.shape == (220, 145, 145):
            raw = raw.transpose(1, 2, 0)
        if raw.shape != (145, 145, 220):
            raise ValueError(f'Unexpected Indian Pines raw shape {raw.shape}')
        excluded = set()
        for lo, hi in s['excluded_channels_1_based']:
            excluded |= set(range(lo, hi + 1))
        keep = np.array([c for c in range(1, 221) if c not in excluded]) - 1
        raw = raw[:, :, keep]
    else:
        import scipy.io as sio
        raw = sio.loadmat(path)[s['mat_key']]
    if raw.shape[-1] != s['L']:
        raise ValueError(f'{name}: expected {s["L"]} bands, found {raw.shape[-1]}')
    return raw


def load_gt(name, data_root, strict=False):
    s = spec(name)
    path = _path(data_root, name, 'gt')
    _check_file(path, s['sha256'].get('gt'), strict)
    if name == 'IP':
        import tifffile
        gt = tifffile.imread(path)
    else:
        import scipy.io as sio
        gt = sio.loadmat(path)[s['gt_key']]
    return np.asarray(gt, np.int64)


def fit_monitor_rows(name, H):
    s = spec(name)
    if name == 'IP':
        return tuple(s['fit_pixel_rows']), tuple(s['monitor_pixel_rows'])
    fit_rows = int(round(.78 * H))
    mon_rows = int(round(.117 * H))
    return (0, fit_rows - 1), (fit_rows, fit_rows + mon_rows - 1)


class Scene:
    """Label-free selector data: fit-only min-max cube, fitting patch origins, fitting and monitoring row blocks."""

    def __init__(self, name, data_root, strict=False):
        s = spec(name)
        self.name = name
        raw = np.asarray(load_raw(name, data_root, strict), np.float32)
        H, W, L = raw.shape
        self.H, self.W, self.L = H, W, L
        self.fit_rows, self.mon_rows = fit_monitor_rows(name, H)
        fit = raw[:self.fit_rows[1] + 1].reshape(-1, L)
        self.lo, self.hi = fit.min(0), fit.max(0)
        self.cube = ((raw - self.lo) / np.maximum(self.hi - self.lo, 1e-12)).astype(np.float32)
        last = self.fit_rows[1] + 1 - PATCH
        valid = np.array([(r, c) for r in range(last + 1) for c in range(W - PATCH + 1)])
        if name == 'IP':
            self.train_origins = valid
        else:
            rng = np.random.default_rng(s['fit_origin_seed'])
            self.train_origins = valid[np.sort(rng.choice(len(valid), s['fit_patches'], replace=False))]
        if len(self.train_origins) != s['fit_patches']:
            raise ValueError(f'{name}: {len(self.train_origins)} fitting patches, expected {s["fit_patches"]}')

    def groups(self, k):
        return [a.tolist() for a in np.array_split(np.arange(self.L), k)]

    def uniform(self, k):
        return [int(x) for x in np.floor(np.linspace(0, self.L - 1, k))]


def extract_patches(cube, origins, patch_size=PATCH):
    """N x 1 x L x p x p float32 patches from upper-left origins."""
    origins = np.asarray(origins, dtype=np.int64).reshape(-1, 2)
    h, w, bands = cube.shape
    if np.any(origins < 0) or np.any(origins[:, 0] + patch_size > h) or np.any(origins[:, 1] + patch_size > w):
        raise ValueError('Patch origin exceeds scene boundary')
    out = np.empty((len(origins), 1, bands, patch_size, patch_size), np.float32)
    for i, (row, col) in enumerate(origins):
        out[i, 0] = cube[row:row + patch_size, col:col + patch_size].transpose(2, 0, 1)
    return out


def partitions(name, gt):
    """Classifier partitions {seed: (train_indices, test_indices)} over the flattened labelled pixels."""
    s = spec(name)
    flat = np.asarray(gt, np.int64).reshape(-1)
    C = int(flat.max())
    out = {}
    for seed in experiment_config()['partition_seeds']:
        rng = np.random.default_rng(seed)
        if name == 'IP':
            tr, te = [], []
            for c in range(1, C + 1):
                idx = rng.permutation(np.flatnonzero(flat == c))
                n = max(1, int(np.floor(.1 * len(idx))))
                tr.append(idx[:n])
                te.append(idx[n:])
            train, test = np.sort(np.concatenate(tr)), np.sort(np.concatenate(te))
        else:
            tr = []
            for c in range(1, C + 1):
                idx = np.flatnonzero(flat == c)
                n = int(np.floor(.1 * len(idx)))
                if c == s['capped_class']:
                    n = min(n, 1000)
                tr.append(np.sort(rng.choice(idx, n, replace=False)))
            train = np.sort(np.concatenate(tr))
            test = np.setdiff1d(np.flatnonzero(flat > 0), train)
        out[seed] = (train, test)
    return out


def check_partitions(name, parts):
    """Compare the regenerated partitions with the digests of the partitions used in the manuscript."""
    expected = spec(name)['partition_digests']
    return {str(seed): array_digest(train) == expected[str(seed)]['train'] and array_digest(test) == expected[str(seed)]['test']
            for seed, (train, test) in parts.items()}
