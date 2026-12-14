"""SVM and EPF-G-g classification of selected bands, and OA / AA / Cohen's kappa."""
import time
import warnings

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import SVC

C_GRID = [float(10.0 ** i) for i in range(-2, 5)]
GAMMA_GRID = [float(2.0 ** i) for i in range(-3, 5)]
EPF_RADIUS = 3
EPF_EPSILON = .01


def estimator(C=1., gamma=1.):
    """Per-feature min-max scaling to [-1, 1] and one-against-all RBF SVMs."""
    return Pipeline([('scale', MinMaxScaler(feature_range=(-1, 1), clip=False)),
                     ('ovr', OneVsRestClassifier(SVC(C=C, gamma=gamma, kernel='rbf', probability=False, tol=.001,
                                                     shrinking=True, class_weight=None, cache_size=256), n_jobs=1))])


def grid():
    return [(c, g) for c in C_GRID for g in GAMMA_GRID]


def guided_filter(guide, values, radius=EPF_RADIUS, epsilon=EPF_EPSILON):
    """Grey-scale guided filter with clipped, count-normalised square windows."""
    guide, values = np.asarray(guide, dtype=np.float64), np.asarray(values, dtype=np.float64)
    size = 2 * radius + 1
    support = uniform_filter(np.ones_like(guide), size=size, mode='constant')

    def mean(value):
        if value.ndim == 3:
            return uniform_filter(value, size=(size, size, 1), mode='constant') / support[..., None]
        return uniform_filter(value, size=size, mode='constant') / support

    g = guide[..., None] if values.ndim == 3 else guide
    mean_g = mean(guide)
    variance = mean(guide * guide) - mean_g * mean_g
    if values.ndim == 3:
        mean_g, variance = mean_g[..., None], variance[..., None]
    mean_p = mean(values)
    a = (mean(g * values) - mean_g * mean_p) / (variance + epsilon)
    b = mean_p - a * mean_g
    return mean(a) * g + mean(b)


def pc1_guide(scaled_features, shape):
    """First principal component of the scaled selected features, rescaled to [0, 1]."""
    pc = PCA(n_components=1, svd_solver='full').fit_transform(scaled_features).reshape(shape, order='C')
    span = float(np.ptp(pc))
    return np.zeros(shape, dtype=float) if span == 0 else (pc - pc.min()) / span


def classify(raw, gt, bands, train, split_seed):
    """Five-fold grid search on the training pixels, SVM full-scene map, and EPF-G-g map from the same fitted SVM."""
    H, W = gt.shape
    y = gt.reshape(-1)
    C = int(y.max())
    yT = y[train]
    X = np.ascontiguousarray(np.asarray(raw, np.float64)[..., list(bands)].reshape(-1, len(bands)))
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore', message='The least populated class')
        folds = list(StratifiedKFold(5, shuffle=True, random_state=int(split_seed)).split(np.zeros(len(yT)), yT))
    for fit_idx, _ in folds:
        if not np.array_equal(np.unique(yT[fit_idx]), np.arange(1, C + 1)):
            raise ValueError('Every class must occur in each inner training fold')
    t0 = time.perf_counter()
    G = grid()
    counts = []
    for c, g in G:
        n = 0
        for fit_idx, val_idx in folds:
            m = estimator(C=c, gamma=g).fit(X[train[fit_idx]], yT[fit_idx])
            n += int((m.predict(X[train[val_idx]]) == yT[val_idx]).sum())
        counts.append(n)
    counts = np.array(counts)
    best = int(np.flatnonzero(counts == counts.max())[0])
    c, g = G[best]
    model = estimator(C=c, gamma=g).fit(X[train], yT)
    svm = model.predict(X).reshape(H, W)
    guide = pc1_guide(model.named_steps['scale'].transform(X), (H, W))
    classes = np.arange(1, C + 1)
    onehot = (svm[..., None] == classes).astype(np.float64)
    epf = classes[guided_filter(guide, onehot).argmax(-1)]
    return {'svm_map': svm.astype(np.int8), 'epf_map': epf.astype(np.int8), 'inner_counts': counts, 'grid_index': best,
            'C': c, 'gamma': g, 'seconds': time.perf_counter() - t0}


def metrics(y, p, C):
    """OA (%), AA (%) and Cohen's kappa on the test pixels."""
    cm = np.zeros((C, C), np.int64)
    np.add.at(cm, (y - 1, p - 1), 1)
    n = cm.sum()
    oa = np.trace(cm) / n
    pe = float(cm.sum(1).astype(float) @ cm.sum(0).astype(float)) / (n * n)
    recall = np.diag(cm) / cm.sum(1)
    return {'OA': 100 * float(oa), 'AA': 100 * float(recall.mean()), 'kappa': float((oa - pe) / (1 - pe)),
            'class_accuracy': (100 * recall).tolist()}


def evaluate_bands(raw, gt, bands, parts):
    """Metrics for SVM and EPF-G-g on every classifier partition."""
    y = gt.reshape(-1)
    C = int(y.max())
    out = []
    for seed, (train, test) in parts.items():
        r = classify(raw, gt, bands, train, seed)
        out.append({'partition_seed': int(seed), 'C': r['C'], 'gamma': r['gamma'],
                    'SVM': metrics(y[test], r['svm_map'].reshape(-1)[test].astype(np.int64), C),
                    'EPF-G-g': metrics(y[test], r['epf_map'].reshape(-1)[test].astype(np.int64), C)})
    return out


def summarise(per_selector):
    """Mean over partitions within each selector seed, then mean and SD over selector means."""
    summary = {}
    for clf in ('SVM', 'EPF-G-g'):
        summary[clf] = {}
        for key in ('OA', 'AA', 'kappa'):
            means = [np.mean([p[clf][key] for p in parts]) for parts in per_selector]
            summary[clf][key] = float(np.mean(means))
            summary[clf][key + '_selector_sd'] = float(np.std(means, ddof=1)) if len(means) > 1 else 0.0
    return summary
