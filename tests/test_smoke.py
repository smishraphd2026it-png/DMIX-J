"""Synthetic-input smoke tests (no dataset files or GPU required)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmixj.data import extract_patches
from dmixj.evaluate import classify, guided_filter, metrics, summarise
from dmixj.model import DMIX, BandSelector, cae3d, deployed, grouped_mask, inherited_cae
from dmixj.monitor import RidgeMonitor
from dmixj.objective import calibrate_scales, cvar, objective, per_pixel_residual, residual_terms
from dmixj.train import calibration_cae, get_scales
from dmixj.utils import CONFIG_DIR, experiment_config, read_json


class SyntheticScene:
    def __init__(self, L=24, H=40, W=30, seed=0):
        rng = np.random.default_rng(seed)
        base = rng.random((H, W, 3)).astype(np.float32)
        mix = rng.random((3, L)).astype(np.float32)
        self.cube = (base @ mix / 3).astype(np.float32)
        self.name, self.L, self.H, self.W = 'synthetic', L, H, W
        self.fit_rows, self.mon_rows = (0, 29), (30, 39)
        self.train_origins = np.array([(r, c) for r in range(0, 23) for c in range(0, W - 7)])

    def groups(self, k):
        return [a.tolist() for a in np.array_split(np.arange(self.L), k)]

    def uniform(self, k):
        return [int(x) for x in np.floor(np.linspace(0, self.L - 1, k))]


def test_config_values():
    cfg = experiment_config()
    assert cfg['selector_seeds'] == [42, 123, 2024]
    assert cfg['partition_seeds'] == [42, 123, 2024, 3407, 777]
    assert cfg['band_budgets'] == [10, 11, 12, 13, 14, 15, 20, 25, 30, 35, 40, 45, 50]
    assert cfg['primary_budget'] == {'IP': 15, 'PaviaU': 10, 'Salinas': 15}
    assert {n: d['L'] for n, d in cfg['datasets'].items()} == {'IP': 185, 'PaviaU': 103, 'Salinas': 204}
    t = cfg['training']
    assert (t['epochs'], t['batch_size'], t['patch_size']) == (100, 32, 8)


def test_exact_band_count_every_budget():
    cfg = experiment_config()
    for name, d in cfg['datasets'].items():
        L = d['L']
        for k in cfg['band_budgets']:
            groups = [a.tolist() for a in np.array_split(np.arange(L), k)]
            z = torch.randn(L)
            mask = grouped_mask(z, 0.5, groups)
            assert float(mask.sum()) == k
            assert all(float(mask[g].sum()) == 1.0 for g in groups)
            S = deployed(z, groups)
            assert len(S) == len(set(S)) == k
            assert all(sum(b in g for b in S) == 1 for g in groups)


def test_straight_through_gradient_reaches_logits():
    groups = [a.tolist() for a in np.array_split(np.arange(12), 3)]
    z = torch.randn(12, requires_grad=True)
    (grouped_mask(z, 1.0, groups) * torch.arange(12.)).sum().backward()
    assert z.grad is not None and torch.isfinite(z.grad).all() and z.grad.abs().sum() > 0


def test_decoder_shapes():
    for L in (185, 103, 204):
        x = torch.rand(2, 1, L, 8, 8)
        assert DMIX(L)(x).shape == x.shape
    x = torch.rand(2, 1, 185, 8, 8)
    assert cae3d((58, 65))(x).shape == x.shape
    for L in (103, 204):
        x = torch.rand(2, 1, L, 8, 8)
        assert inherited_cae((40, 33))(x).shape == x.shape


def test_dmix_parameter_count_matches_manuscript():
    for L, expected in ((185, 171826), (103, 161166), (204, 174296)):
        model = BandSelector(DMIX(L), L, 42)
        assert sum(p.numel() for p in model.parameters()) == expected


def test_decoder_sees_only_selected_bands():
    L = 20
    model = BandSelector(DMIX(L), L, 0)
    mask = torch.zeros(L)
    mask[[1, 5, 9]] = 1
    x = torch.rand(1, 1, L, 8, 8)
    y = x.clone()
    y[:, :, [0, 2, 3, 4]] += 10.0
    assert torch.equal(model.reconstruct(x, mask), model.reconstruct(y, mask))


def test_objective_and_scales():
    scene = SyntheticScene()
    x = torch.from_numpy(extract_patches(scene.cube, scene.train_origins[:32]))
    pred = x + 0.01 * torch.randn_like(x)
    es, ed = residual_terms(pred, x)
    assert es.shape == ed.shape == (32, 36)
    r = per_pixel_residual(es, ed, {'s_spec': 1.0, 's_sp': 1.0})
    assert float(cvar(r)) >= float(r.mean())
    cae = cae3d((9, 9))
    s = calibrate_scales(cae, scene, 4)
    assert all(np.isfinite(v) and v > 0 for v in s.values())
    assert abs(s['m0'] - 2.0) < 1e-4
    for loss in ('full', 'no_spatial', 'no_tail'):
        assert torch.isfinite(objective(per_pixel_residual(es, ed, s, loss), s, loss))


def test_frozen_scales_and_calibration_checkpoints():
    cfg = experiment_config()
    for name in cfg['datasets']:
        cae = calibration_cae(name)
        assert sum(p.numel() for p in cae.parameters()) > 0
        for k in cfg['band_budgets']:
            assert (CONFIG_DIR / 'scales' / name / f'scales_k{k}_full.json').exists()
        assert (CONFIG_DIR / 'scales' / name / f"scales_k{cfg['primary_budget'][name]}_nospatial.json").exists()


def test_monitor_is_independent_of_decoder_weights():
    scene = SyntheticScene()
    k = 4
    groups = scene.groups(k)
    mon = RidgeMonitor(scene, k)
    assert abs(mon.score(scene.uniform(k))['M'] - 2.0) < 1e-12
    model = BandSelector(DMIX(scene.L), scene.L, 1)
    S = deployed(model.logits.detach(), groups)
    before = mon.score(S)
    with torch.no_grad():
        for p in model.decoder.parameters():
            p.add_(torch.randn_like(p))
    assert deployed(model.logits.detach(), groups) == S
    assert mon.score(S) == before


def test_one_training_step():
    scene = SyntheticScene()
    k = 4
    groups = scene.groups(k)
    model = BandSelector(DMIX(scene.L), scene.L, 0)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.from_numpy(extract_patches(scene.cube, scene.train_origins[:32]))
    scales = {'s_spec': 1.0, 's_sp': 1.0, 'm0': 1.0, 'c0': 1.0}
    before = model.logits.detach().clone()
    mask = grouped_mask(model.logits, 1.0, groups)
    es, ed = residual_terms(model.reconstruct(x, mask), x)
    loss = objective(per_pixel_residual(es, ed, scales), scales)
    loss.backward()
    opt.step()
    assert torch.isfinite(loss)
    assert not torch.equal(before, model.logits.detach())


def test_guided_filter_and_metrics():
    guide = np.random.default_rng(0).random((20, 20))
    const = np.full((20, 20, 3), 1 / 3)
    assert np.allclose(guided_filter(guide, const), 1 / 3)
    y = np.array([1, 1, 2, 2, 3, 3])
    p = np.array([1, 2, 2, 2, 3, 1])
    from sklearn.metrics import accuracy_score, cohen_kappa_score, recall_score
    m = metrics(y, p, 3)
    assert abs(m['OA'] - 100 * accuracy_score(y, p)) < 1e-9
    assert abs(m['AA'] - 100 * recall_score(y, p, average='macro')) < 1e-9
    assert abs(m['kappa'] - cohen_kappa_score(y, p)) < 1e-9


def test_classification_pipeline():
    rng = np.random.default_rng(0)
    H, W, L = 20, 20, 6
    gt = np.zeros((H, W), np.int64)
    gt[:, :7], gt[:, 7:14], gt[:, 14:] = 1, 2, 3
    raw = rng.normal(size=(H, W, L)) + gt[..., None]
    flat = gt.reshape(-1)
    train = np.sort(np.concatenate([rng.choice(np.flatnonzero(flat == c), 15, replace=False) for c in (1, 2, 3)]))
    r = classify(raw, gt, [0, 2, 4], train, 42)
    assert r['svm_map'].shape == r['epf_map'].shape == (H, W)
    assert len(r['inner_counts']) == 56
    s = summarise([[{'SVM': {'OA': 1, 'AA': 1, 'kappa': 0}, 'EPF-G-g': {'OA': 2, 'AA': 2, 'kappa': 0}}]])
    assert s['SVM']['OA'] == 1


def test_frozen_selections_are_valid():
    cfg = experiment_config()
    recs = read_json(CONFIG_DIR / 'frozen_selections.json')['records']
    assert len(recs) == 153
    for r in recs:
        L = cfg['datasets'][r['dataset']]['L']
        groups = [a.tolist() for a in np.array_split(np.arange(L), r['k'])]
        assert len(r['selected']) == r['k']
        assert all(sum(b in g for b in r['selected']) == 1 for g in groups)
