"""Train DMIX-J (or a matched variant) on one scene and export the selected bands."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dmixj.data import DATASETS, Scene
from dmixj.train import VARIANTS, train
from dmixj.utils import experiment_config


def main():
    cfg = experiment_config()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--k', type=int, help='band budget (default: primary budget of the dataset)')
    p.add_argument('--seeds', type=int, nargs='+', default=cfg['selector_seeds'])
    p.add_argument('--variant', default='dmixj', choices=sorted(VARIANTS))
    p.add_argument('--data-root', default='data')
    p.add_argument('--out', default='runs')
    p.add_argument('--device', default=None, help='cuda or cpu (default: cuda when available)')
    p.add_argument('--recalibrate', action='store_true', help='recompute loss scales from the calibration CAE instead of configs/scales')
    p.add_argument('--no-resume', action='store_true')
    a = p.parse_args()
    k = a.k or cfg['primary_budget'][a.dataset]
    scene = Scene(a.dataset, a.data_root)
    for seed in a.seeds:
        rec = train(scene, k, seed, a.variant, a.out, resume=not a.no_resume, recalibrate=a.recalibrate, device=a.device)
        print(f"{a.dataset} {rec['method']} k={k} seed={seed} epoch={rec['chosen_epoch']} selected={rec['selected']}", flush=True)


if __name__ == '__main__':
    main()
