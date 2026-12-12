"""Validate the actual step-5001 batch without touching the training budget."""
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

import rgb_correction_v1_core as core
import rgb_correction_v1_e4_core as e4
import rgb_correction_v1_e4_fastcache as fast
from rgb_correction_v1_e5_zero import RUN, ZERO, SPEC, SEEDS, metric_model


def atomic_checkpoint(path, payload):
    staging = path.with_suffix('.tmp')
    with staging.open('wb') as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(staging, path)
    dir_fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def actual_loss(head, metric, cal, batch):
    z, b, y, _ = batch
    pre = b + head(z)[..., 3:-3, 3:-3]
    return (pre-y).square().mean()/cal['M0'] + .10*metric(pre.clamp(0, 1), y, normalize=True).mean()/cal['P0']


def measure(call):
    torch.cuda.synchronize()
    start = perf_counter()
    result = call()
    torch.cuda.synchronize()
    return result, perf_counter() - start


def deny_gt(row, kind):
    if kind != 'input':
        raise AssertionError(f'Unexpected read in prediction: {kind}')
    return original_image(row, kind)


original_image = core.image


def main():
    with (RUN / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        core.setup(20261203)
        metric = metric_model()
        train, dev = e4.rows()
        cache = e4.E4Cache(train, dev, e4.load_cal())
        audit = json.loads((ZERO / 'sampling_and_parent_state.json').read_text())
        historical_meta = cache.meta.copy()
        native = {}
        samples = {d['sample_id'] for s in SEEDS for d in audit[str(s)]['next_batch']}
        # Old hash differences are recorded before an isolated diagnostic is allowed to continue.
        for sid in sorted(samples):
            old = cache.meta.pop(sid)
            with patch.object(core, 'image', deny_gt):
                _, cold = measure(lambda: cache.get(cache.allowed[sid]))
            new = cache.meta[sid]
            native[sid] = dict(cold_seconds=cold, old_B=old['B_sha256'], new_B=new['B_sha256'],
                               old_X=old['X_sha256'], new_X=new['X_sha256'])
        results = []
        for seed in SEEDS:
            parent = Path(SPEC['parents'][str(seed)]['path'])
            saved, head, opt, _ = e4.parent_state(seed, parent)
            desc = audit[str(seed)]['next_batch']
            initial = core.object_hash(head.state_dict()), core.object_hash(opt.state_dict())
            rng = core.rng_state()
            checks = []
            for label, route in e4.A_CONDITIONS.items():
                reference, slow_s = measure(lambda: cache.batch(desc, route))
                accelerated, fast_s = measure(lambda: fast.fast_batch(cache, desc, route))
                assert all(torch.equal(x, y) for x, y in zip(reference[:3], accelerated[:3]))
                assert all(reference[3][k] == v for k, v in accelerated[3].items())
                with torch.no_grad():
                    expected = actual_loss(head, metric, cache.cal, reference)
                actual = actual_loss(head, metric, cache.cal, accelerated)
                assert torch.equal(expected, actual) and torch.isfinite(actual)
                actual.backward()
                grad = head.first.weight.grad[:, 108:]
                norms = [float(grad[:, j].norm()) for j in range(2)]
                assert np.isfinite(norms).all() and all((norms[j] > 0) == (route[j] != 'zero') for j in range(2))
                assert all(p.grad is None for model in (cache.model, cache.rain, cache.structure, metric)
                           for p in model.parameters())
                opt.zero_grad(set_to_none=True)
                checks.append(dict(route=label, reference_seconds=slow_s, alternate_seconds=fast_s,
                                   batch_hashes=accelerated[3], loss=float(actual.detach()), slot_gradient_norms=norms))
            row = cache.allowed[desc[0]['sample_id']]
            y, x = desc[0]['y'], desc[0]['x']
            with torch.no_grad(), patch.object(core, 'image', deny_gt), patch.object(e4, 'image', deny_gt), patch.object(fast, 'image', deny_gt):
                z, b, _ = cache.aligned(row, e4.A_CONDITIONS['0'])
                target_free, *_ = fast.fast_batch(cache, desc, e4.A_CONDITIONS['0'], targets=False)
                full = head(z)
                cropped = head(target_free[:1])[..., 3:-3, 3:-3]
                halo_err = float((full[..., y:y+128, x:x+128] - cropped).abs().max())
                assert halo_err <= 1e-6
                reconstruction = np.clip(b[0].cpu().numpy() + full[0].cpu().numpy(), 0, 1)
                assert np.array_equal((b+full).clamp(0, 1)[0].cpu().numpy(), reconstruction)
                reference_prediction = core.digest(head(target_free))
            assert initial == (core.object_hash(head.state_dict()), core.object_hash(opt.state_dict()))
            assert core.object_hash(rng) == core.object_hash(core.rng_state())
            out = ZERO / f'diagnostic_restore_{seed}.pth'
            payload = {**saved, 'head': head.state_dict(), 'optimizer': opt.state_dict(), 'rng': rng,
                       'sampler_cursor': 40000, 'last_event_id': None}
            payload.pop('logs', None)
            _, save_seconds = measure(lambda: atomic_checkpoint(out, payload))
            state, restored, _, _ = e4.parent_state(seed, out)
            assert state['next_batch'] == desc and state['sampler_cursor'] == 40000 and state['last_event_id'] is None
            with torch.no_grad():
                assert core.digest(restored(target_free)) == reference_prediction
            assert core.object_hash(core.rng_state()) == core.object_hash(rng)
            results.append(dict(seed=seed, batch_step=5001, halo_max_abs=halo_err, route_checks=checks,
                                gt_reader_denied=True, restore_pass=True, checkpoint_save_seconds=save_seconds,
                                prediction_hash=reference_prediction))
        drift = sum(v['old_B'] != v['new_B'] or v['old_X'] != v['new_X'] for v in native.values())
        assert cache.frozen_hashes() == cache.frozen_initial
        assert all(s in historical_meta for s in native)
        report = dict(status='diagnostic_pass', across_device_native_drift=drift, route_loss_checks=12,
                      optimizer_updates=0, sealed_test_pixels_read=0, native_cache=native, seeds=results)
        core.write_json(ZERO / 'actual_step5001.json', report)
        print('E5 actual step5001: 12 route/loss checks, native drift', drift, '/', len(native), flush=True)


if __name__ == '__main__':
    main()
