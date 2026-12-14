"""Normalised mean-plus-tail spectral-spatial reconstruction objective and fixed loss-scale calibration."""
import numpy as np
import torch

from .data import extract_patches

Q_LEVEL = .95


def interior_diff(v):
    c = v[..., 1:-1, 1:-1]
    return c - (v[..., :-2, 1:-1] + v[..., 2:, 1:-1] + v[..., 1:-1, :-2] + v[..., 1:-1, 2:]) / 4


def residual_terms(pred, x):
    """Per interior pixel: band-mean squared spectral error and band-mean squared local-difference error."""
    es = (pred[..., 1:-1, 1:-1] - x[..., 1:-1, 1:-1]).square().mean(2).flatten(1)
    ed = (interior_diff(pred) - interior_diff(x)).square().mean(2).flatten(1)
    return es, ed


def cvar(r, q=Q_LEVEL):
    t = torch.quantile(r.detach(), q)
    return t + torch.relu(r - t).mean() / (1 - q)


def per_pixel_residual(es, ed, scales, loss='full'):
    if loss == 'no_spatial':
        return (es / scales['s_spec']).flatten()
    return (es / scales['s_spec'] + ed / scales['s_sp']).flatten()


def objective(r, scales, loss='full'):
    mean_term = r.mean() / scales['m0']
    if loss == 'no_tail':
        return mean_term
    return mean_term + cvar(r) / scales['c0']


def calibrate_scales(cae, scene, k, loss='full', device='cpu'):
    """Fixed calibration CAE (eval mode), uniform-k mask, 64 deterministic fitting patches."""
    cae = cae.to(device).eval()
    origins = scene.train_origins[np.linspace(0, len(scene.train_origins) - 1, 64, dtype=int)]
    x = torch.from_numpy(extract_patches(scene.cube, origins)).to(device)
    mask = torch.zeros(scene.L, device=device)
    mask[scene.uniform(k)] = 1
    with torch.no_grad():
        es, ed = residual_terms(cae(x * mask[None, None, :, None, None]), x)
        s_spec = float(es.mean())
        s_sp = float(ed.mean())
        r = per_pixel_residual(es, ed, {'s_spec': s_spec, 's_sp': s_sp}, loss)
        m0 = float(r.mean())
        c0 = float(cvar(r))
    return {'s_spec': s_spec, 's_sp': s_sp, 'm0': m0, 'c0': c0}
