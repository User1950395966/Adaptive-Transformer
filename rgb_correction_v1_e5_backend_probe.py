"""Diagnose the frozen RGB backbone hash mismatch without substituting output."""
import fcntl
import os

import numpy as np
import torch

from rgb_correction_v1_core import digest, image, pad_input, setup, write_json
from rgb_correction_v1_e4_core import E4, OLD, E4Cache, load_cal, parent_state, rows
from rgb_correction_v1_e5_zero import RUN, SPEC, ZERO, read_csv


@torch.no_grad()
def main():
    with (RUN / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        setup(20261203)
        train, dev = rows()
        cache = E4Cache(train, dev, load_cal())
        _, head, _, _ = parent_state(401, SPEC['parents']['401']['path'])
        old = {r['sample_id']: r for r in read_csv(E4 / 'evaluation/E4_A/0/401/5000/whole_per_image.csv')}
        by_shape = {}
        for row in dev:
            by_shape.setdefault((row['input']['height'], row['input']['width']), row)
        results = []
        for row in list(by_shape.values())[:4]:
            sid = row['sample_id']
            key = sid.replace('/', '_')
            meta = cache.meta.pop(sid)
            z, b, _ = cache.aligned(row)
            with np.load(OLD / 'evaluation/T0/maps' / f'{key}.npz') as data:
                target = data['B']
            assert digest(target) == old[sid]['B_hash'] == meta['B_sha256']
            h, w = target.shape[-2:]

            def compare(raw):
                out = raw[..., :h, :w].clamp(0, 1)[0].cpu().numpy()
                return dict(B_hash_match=digest(out) == digest(target), raw_hash_match=digest(raw) == meta['raw_sha256'],
                            B_max_abs=float(np.max(np.abs(out-target))), B_changed_elements=int((out != target).sum()))

            xp, _ = pad_input(image(row, 'input').cuda())
            trials = []
            for benchmark, deterministic, enabled in [(False, False, True), (False, True, True),
                                                       (True, False, True), (False, False, False)]:
                with torch.backends.cudnn.flags(enabled=enabled, benchmark=benchmark, deterministic=deterministic, allow_tf32=False):
                    raw = cache.model(xp)
                trials.append(dict(benchmark=benchmark, deterministic=deterministic, enabled=enabled,
                                   X_hash_match=digest(cache.base.captured['x'][0]) == meta['X_sha256'], **compare(raw)))
            # Attribution only: this uses archived dev RGB and cannot certify native inference.
            locked_b = torch.from_numpy(target)[None].cuda()
            z[:, 99:102] = locked_b
            z[:, 102:105] = z[:, 96:99] - locked_b
            c = head(z)
            results.append(dict(sample_id=sid, shape=[h, w], trials=trials,
                                locked_B_diagnostic=dict(shared_match=digest(z[:, :108]) == old[sid]['shared_hash'],
                                                         correction_match=digest(c[0]) == old[sid]['c_sha256'],
                                                         output_match=digest((locked_b+c).clamp(0, 1)[0]) == old[sid]['output_sha256'])))
        legacy = os.environ.get('TORCH_CUDNN_V8_API_DISABLED') == '1'
        write_json(ZERO / ('backend_legacy_probe.json' if legacy else 'backend_current_probe.json'), dict(
            legacy_cudnn=legacy, gpu=torch.cuda.get_device_name(), results=results, optimizer_updates=0,
            sealed_test_pixels_read=0))
        print('E5 backend probe', 'legacy' if legacy else 'current',
              [[trial['B_hash_match'] for trial in result['trials']] for result in results], flush=True)


if __name__ == '__main__':
    main()
