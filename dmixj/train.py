"""DMIX-J training, decoder-independent checkpoint selection and final band extraction."""
import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import extract_patches
from .model import DMIX, BandSelector, cae3d, deployed, grouped_mask, inherited_cae
from .monitor import RidgeMonitor
from .objective import calibrate_scales, objective, per_pixel_residual, residual_terms
from .utils import (REPO_ROOT, atomic_save, configure_torch, digest, experiment_config, read_json, restore_rng,
                    rng_state, seed_all, write_json)

VARIANTS = {
    'dmixj': {'loss': 'full', 'decoder': 'DMIX', 'opt': 'frozen', 'tag': 'DMIX-J'},
    'no_spatial': {'loss': 'no_spatial', 'decoder': 'DMIX', 'opt': 'frozen', 'tag': 'DMIX-J-noSpatial'},
    'no_tail': {'loss': 'no_tail', 'decoder': 'DMIX', 'opt': 'frozen', 'tag': 'DMIX-J-noTail'},
    'cae3d_decoder': {'loss': 'full', 'decoder': 'D3D', 'opt': 'frozen', 'tag': 'D3D-F'},
    'article_schedule': {'loss': 'full', 'decoder': 'DMIX', 'opt': 'article', 'tag': 'DMIX-J-optArticle'},
}


def scales_file(name, k, loss):
    return REPO_ROOT / 'configs' / 'scales' / name / f"scales_k{k}_{'nospatial' if loss == 'no_spatial' else 'full'}.json"


def calibration_cae(name):
    cfg = experiment_config()['datasets'][name]
    cae = cae3d(tuple(cfg['cae_kernels']))
    cae.load_state_dict(torch.load(REPO_ROOT / cfg['calibration_checkpoint'], map_location='cpu', weights_only=True))
    return cae


def get_scales(scene, k, loss, recalibrate=False, device='cpu'):
    path = scales_file(scene.name, k, loss)
    if path.exists() and not recalibrate:
        s = read_json(path)
        return {key: s[key] for key in ('s_spec', 's_sp', 'm0', 'c0')}
    return calibrate_scales(calibration_cae(scene.name), scene, k, loss, device)


def build_model(scene, seed, decoder):
    seed_all(seed + 5000)
    if decoder == 'DMIX':
        dec = DMIX(scene.L)
    else:
        dec = inherited_cae(experiment_config()['datasets'][scene.name]['cae_kernels'])
    return BandSelector(dec, scene.L, seed)


def train(scene, k, seed, variant='dmixj', out_dir='runs', resume=True, recalibrate=False, device=None, log_every=10,
          stop_after_epoch=None):
    """Train one selector and return its record; the checkpoint with the lowest monitor score M is retained."""
    hp = experiment_config()['training']
    v = VARIANTS[variant]
    configure_torch()
    device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    run = Path(out_dir) / scene.name / f"{v['tag']}_k{k}_seed{seed}"
    run.mkdir(parents=True, exist_ok=True)
    groups = scene.groups(k)
    scales = get_scales(scene, k, v['loss'], recalibrate, device)
    monitor = RidgeMonitor(scene, k)
    identity = {'method': v['tag'], 'dataset': scene.name, 'seed': seed, 'L': scene.L, 'k': k, **{x: v[x] for x in ('loss', 'decoder', 'opt')},
                'scales': scales, 'training': hp}
    signature = digest(identity)
    done = run / 'completed.json'
    if done.exists():
        c = read_json(done)
        if c['signature'] == signature:
            return c['record']
    write_json(run / 'identity.json', {**identity, 'signature': signature})

    model = build_model(scene, seed, v['decoder']).to(device)
    patches = torch.from_numpy(extract_patches(scene.cube, scene.train_origins, hp['patch_size']))
    nfit = len(patches)
    batch_size, epochs = hp['batch_size'], hp['epochs']
    if v['opt'] == 'frozen':
        opt = torch.optim.Adam(model.parameters(), lr=hp['lr'])
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, hp['cosine_t_max'], eta_min=hp['eta_min'])
    else:
        a = hp['article_schedule']
        opt = torch.optim.Adam(model.parameters(), lr=a['lr'])
        sched = torch.optim.lr_scheduler.StepLR(opt, step_size=a['step_size'], gamma=a['gamma'])
    gen = torch.Generator(device=device).manual_seed(seed + 70000)

    hist, e0, b0, updates, best, elapsed = [], 1, 0, 0, float('inf'), 0.
    loss_sum = 0.
    latest = run / 'latest.pt'
    if latest.exists() and resume:
        ck = torch.load(latest, map_location=device, weights_only=False)
        if ck['signature'] == signature:
            model.load_state_dict(ck['model'])
            opt.load_state_dict(ck['optimizer'])
            sched.load_state_dict(ck['scheduler'])
            restore_rng(ck['rng'])
            gen.set_state(ck['gumbel'].cpu())
            hist, e0, b0, updates, best, elapsed, loss_sum = (ck['history'], ck['next_epoch'], ck['next_batch'], ck['updates'],
                                                              ck['best'], ck['elapsed'], ck['loss_sum'])
    start = time.perf_counter()

    def save(next_epoch, next_batch, partial):
        state = {'signature': signature, 'model': model.state_dict(), 'optimizer': opt.state_dict(), 'scheduler': sched.state_dict(),
                 'rng': rng_state(), 'gumbel': gen.get_state(), 'history': hist, 'next_epoch': next_epoch, 'next_batch': next_batch,
                 'updates': updates, 'best': best, 'elapsed': elapsed + time.perf_counter() - start, 'loss_sum': partial}
        atomic_save(latest, state)
        return state

    def gumbel(z):
        u = torch.rand(z.shape, device=device, generator=gen).clamp(1e-7, 1 - 1e-7)
        return z - torch.log(-torch.log(u))

    for epoch in range(e0, epochs + 1):
        model.train()
        t = time.perf_counter()
        tau = 10 ** (-min((epoch - 1) / hp['tau_anneal_epochs'], 1))
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch, 303])).permutation(nfit)
        nb = math.ceil(nfit / batch_size)
        for batch in range(b0, nb):
            ids = order[batch * batch_size:(batch + 1) * batch_size]
            x = patches[ids].to(device)
            opt.zero_grad(set_to_none=True)
            mask = grouped_mask(gumbel(model.logits), tau, groups)
            es, ed = residual_terms(model.reconstruct(x, mask), x)
            loss = objective(per_pixel_residual(es, ed, scales, v['loss']), scales, v['loss'])
            loss.backward()
            gn = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]))
            if not (torch.isfinite(loss) and torch.isfinite(gn)):
                raise FloatingPointError(f'non-finite loss or gradient at epoch {epoch}, batch {batch}')
            opt.step()
            updates += 1
            loss_sum += float(loss) * len(ids)
            if updates % 100 == 0:
                save(epoch, batch + 1, loss_sum)
        lr = opt.param_groups[0]['lr']
        sched.step()
        row = {'epoch': epoch, 'updates': updates, 'lr': lr, 'tau': tau, 'loss': loss_sum / nfit, 'epoch_seconds': time.perf_counter() - t}
        improved = False
        if epoch % hp['monitor_every'] == 0:
            model.eval()
            with torch.no_grad():
                lg = model.logits.detach().float().cpu()
            S = deployed(lg, groups)
            m = monitor.score(S)
            row.update(selected=S, M=m)
            if epoch >= hp['monitor_from_epoch'] and m['M'] < best:
                best = m['M']
                improved = True
        hist.append(row)
        state = save(epoch + 1, 0, 0.)
        if improved:
            atomic_save(run / 'chosen.pt', {**state, 'chosen_epoch': epoch, 'selected': S, 'logits': lg.numpy(), 'M': m})
        write_json(run / 'history.json', hist)
        if log_every and epoch % log_every == 0:
            print(scene.name, run.name, 'epoch', epoch, 'loss', round(row['loss'], 5),
                  'M', round(row['M']['M'], 4) if 'M' in row else None, flush=True)
        b0 = 0
        loss_sum = 0.
        if stop_after_epoch and epoch >= stop_after_epoch:
            return hist

    chosen = torch.load(run / 'chosen.pt', map_location='cpu', weights_only=False)
    record = {'dataset': scene.name, 'method': v['tag'], 'variant': variant, 'k': k, 'selector_seed': seed,
              'selected': [int(b) for b in chosen['selected']], 'chosen_epoch': chosen['chosen_epoch'], 'M': chosen['M'],
              'updates': updates, 'training_seconds': elapsed + time.perf_counter() - start,
              'parameter_count': sum(p.numel() for p in model.parameters()), 'signature': signature}
    write_json(run / 'selection.json', record)
    write_json(done, {'signature': signature, 'record': record})
    return record
