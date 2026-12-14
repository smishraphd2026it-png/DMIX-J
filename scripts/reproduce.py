"""Run the reported experiment matrix: band-budget sweep, matched variants and all-band references.

  --stage train      : train every selector of the chosen family (GPU recommended)
  --stage evaluate   : classify the subsets produced by --stage train
  --stage frozen     : classify the subsets reported in the manuscript (configs/frozen_selections.json); CPU only
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmixj.data import DATASETS, Scene, check_partitions, load_gt, load_raw, partitions
from dmixj.evaluate import evaluate_bands, summarise
from dmixj.train import VARIANTS, train
from dmixj.utils import CONFIG_DIR, experiment_config, read_json, write_json


def matrix(dataset, family):
    cfg = experiment_config()
    ks = cfg['band_budgets'] if family == 'budgets' else [cfg['primary_budget'][dataset]]
    variants = ['dmixj'] if family in ('budgets', 'primary') else [v for v in VARIANTS if v != 'dmixj']
    return [(v, k, s) for v in variants for k in ks for s in cfg['selector_seeds']]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--stage', required=True, choices=['train', 'evaluate', 'frozen'])
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--family', default='primary', choices=['primary', 'budgets', 'ablations', 'all_bands'])
    p.add_argument('--data-root', default='data')
    p.add_argument('--runs', default='runs')
    p.add_argument('--out', default='results')
    p.add_argument('--device', default=None)
    a = p.parse_args()

    if a.stage == 'train':
        if a.family == 'all_bands':
            raise SystemExit('all_bands needs no training')
        scene = Scene(a.dataset, a.data_root)
        for v, k, s in matrix(a.dataset, a.family):
            rec = train(scene, k, s, v, a.runs, device=a.device)
            print(a.dataset, v, k, s, rec['selected'], flush=True)
        return

    raw, gt = load_raw(a.dataset, a.data_root), load_gt(a.dataset, a.data_root)
    parts = partitions(a.dataset, gt)
    print('partitions identical to the reported ones:', check_partitions(a.dataset, parts), flush=True)
    groups = {}
    if a.family == 'all_bands':
        groups[('all_bands', raw.shape[-1])] = [list(range(raw.shape[-1]))]
    elif a.stage == 'frozen':
        wanted = {(v, k) for v, k, _ in matrix(a.dataset, a.family)}
        for r in read_json(CONFIG_DIR / 'frozen_selections.json')['records']:
            if r['dataset'] == a.dataset and (r['variant'], r['k']) in wanted:
                groups.setdefault((r['variant'], r['k']), []).append(r['selected'])
    else:
        for v, k, s in matrix(a.dataset, a.family):
            tag = VARIANTS[v]['tag']
            rec = read_json(Path(a.runs) / a.dataset / f'{tag}_k{k}_seed{s}' / 'selection.json')
            groups.setdefault((v, k), []).append(rec['selected'])
    for (v, k), subsets in sorted(groups.items()):
        per = [evaluate_bands(raw, gt, bands, parts) for bands in subsets]
        summary = summarise(per)
        write_json(Path(a.out) / a.dataset / f'{v}_k{k}.json', {'dataset': a.dataset, 'variant': v, 'k': k, 'subsets': subsets,
                                                               'per_subset': per, 'summary': summary})
        print(a.dataset, v, k, {c: round(summary[c]['OA'], 2) for c in summary}, flush=True)


if __name__ == '__main__':
    main()
