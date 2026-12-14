"""SVM and EPF-G-g evaluation of band subsets on the five classifier partitions."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmixj.data import DATASETS, check_partitions, load_gt, load_raw, partitions
from dmixj.evaluate import evaluate_bands, summarise
from dmixj.utils import read_json, write_json


def subsets_from_args(a, L):
    if a.all_bands:
        return [('all_bands', list(range(L)))]
    if a.bands:
        return [('bands', [int(b) for b in a.bands.split(',')])]
    out = []
    for f in a.selection:
        rec = read_json(f)
        rec = rec.get('record', rec)
        out.append((f"seed{rec.get('selector_seed', len(out))}", rec['selected']))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=DATASETS)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--selection', nargs='+', help='selection.json files written by train_select.py (one per selector seed)')
    g.add_argument('--bands', help='comma-separated 0-based retained-band indices')
    g.add_argument('--all-bands', action='store_true')
    p.add_argument('--partitions', type=int, nargs='+', help='subset of partition seeds (default: all five)')
    p.add_argument('--data-root', default='data')
    p.add_argument('--out', help='output JSON file')
    a = p.parse_args()

    raw = load_raw(a.dataset, a.data_root)
    gt = load_gt(a.dataset, a.data_root)
    parts = partitions(a.dataset, gt)
    print('partitions identical to the reported ones:', check_partitions(a.dataset, parts), flush=True)
    if a.partitions:
        parts = {s: parts[s] for s in a.partitions}
    results = []
    for name, bands in subsets_from_args(a, raw.shape[-1]):
        per = evaluate_bands(raw, gt, bands, parts)
        results.append({'subset': name, 'bands': bands, 'partitions': per})
        for r in per:
            print(name, 'partition', r['partition_seed'], 'SVM OA %.2f' % r['SVM']['OA'], 'EPF OA %.2f' % r['EPF-G-g']['OA'], flush=True)
    out = {'dataset': a.dataset, 'results': results, 'summary': summarise([r['partitions'] for r in results])}
    print(json.dumps(out['summary'], indent=2))
    if a.out:
        write_json(a.out, out)


if __name__ == '__main__':
    main()
