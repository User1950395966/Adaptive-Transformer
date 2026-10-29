"""Meaningful CPU engineering checks; no trained-model claims."""
import argparse
import math
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

from capture_attention import aggregate, capture_attention, weighted_normalize
from common import ROOT, build_model, load_checkpoint, pad_input, predict, provenance, to_uint8, write_json
from metrics import evaluate, matlab_y8, mse_psnr, ssim


def run(output):
    torch.set_num_threads(2)
    model = build_model()
    report = {**provenance(), 'seed': 20261029, 'threads': 2,
              'parameters': sum(p.numel() for p in model.parameters()), 'checks': [], 'timings': {}}

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        report['checks'].append(name)

    with torch.inference_mode():
        for size in (32, 64):
            x = torch.rand(1, 3, size, size)
            start = time.perf_counter()
            y = model(x)
            report['timings'][f'{size}x{size}_cpu_seconds'] = time.perf_counter() - start
            check(f'forward_{size}_shape_finite', y.shape == x.shape and torch.isfinite(y).all().item())
            check(f'forward_{size}_repeat_exact', torch.equal(y, model(x)))
        x = torch.rand(1, 3, 32, 32)
        original = model(x)
        layers = [name for name, m in model.named_modules() if m.__class__.__name__ == 'Attention']
        captured = {}
        with capture_attention(model, layers, captured):
            observed = model(x)
        check('all_layers_capture_identity', torch.equal(original, observed))
        with capture_attention(model, [layers[0]], None):
            check('capture_without_retaining_tensors_identity', torch.equal(original, model(x)))
        report['capture_max_abs_diff'] = float((original - observed).abs().max())
        check('capture_detached_cpu', all(not v.requires_grad and v.device.type == 'cpu' for r in captured.values() for v in r.values()))
        layer = layers[0]
        masks = {name: torch.ones_like(r['h'], dtype=torch.bool) for name, r in captured.items()}
        with capture_attention(model, layers, {}, masks=masks):
            check('rho1_full_model_identity', torch.equal(original, model(x)))
        # First decoder operates at 1/4 input resolution.
        with capture_attention(model, [layer], {}, reliability={layer: torch.ones(1, 1, 8, 8)}):
            check('r1_full_model_identity', torch.equal(original, model(x)))
        q, k = torch.randn(1, 2, 5, 16), torch.randn(1, 2, 5, 16)
        q0, k0 = weighted_normalize(q, k)
        qr, kr = weighted_normalize(q, k, torch.full((1, 1, 4, 4), .3))
        check('constant_reliability_cancels', torch.allclose(q0 @ k0.transpose(-2, -1), qr @ kr.transpose(-2, -1), atol=2e-7, rtol=1e-6))
        b = torch.arange(1, 19, dtype=torch.float32).reshape(1, 2, 3, 3) - 8
        v = torch.arange(1, 25, dtype=torch.float32).reshape(1, 2, 3, 4)
        mask = torch.tensor([[[True, False, True], [False, True, True]]])
        masked = aggregate(b, v, mask)
        check('B_column_equals_V_row', torch.equal(masked, b @ (v * mask.unsqueeze(-1))))
        check('gather_equals_mask_hand_tensor', torch.equal(masked, aggregate(b, v, mask, gather=True)))
        for name in layers:
            r = captured[name]
            m = torch.ones_like(r['h'], dtype=torch.bool)
            m[..., 1::2] = False
            check('gather_fp32_' + name, torch.allclose(aggregate(r['B'], r['V'], m), aggregate(r['B'], r['V'], m, True), atol=1e-6, rtol=1e-5))
        masks[layer][..., 0] = False
        with capture_attention(model, [layer], {}, masks=masks):
            changed = model(x)
        check('intervention_changes_output', not torch.equal(original, changed))
        check('context_restores_forward', torch.equal(original, model(x)))
        try:
            with capture_attention(model, [layer], {}):
                raise RuntimeError('controlled exit')
        except RuntimeError:
            pass
        check('context_restores_on_exception', torch.equal(original, model(x)))
        for h, w in ((31, 35), (1, 1), (2, 9), (8, 8)):
            a = np.zeros((h, w, 3), dtype=np.uint8)
            out, padding = predict(model, a)
            check(f'padding_unpadding_{h}_{w}', out.shape == a.shape and np.isfinite(out).all())
            tensor = torch.arange(h * w).reshape(1, 1, h, w).float()
            padded, _ = pad_input(tensor)
            check(f'padding_preserves_content_{h}_{w}', torch.equal(padded[..., :h, :w], tensor))
        # Strict checkpoint and mismatch checks use temporary data-disk files.
        with tempfile.TemporaryDirectory(dir=ROOT / 'runs') as tmp:
            path = Path(tmp) / 'fixture.pth'
            torch.save({'params': model.state_dict()}, path)
            info = load_checkpoint(model, path)
            check('strict_checkpoint_roundtrip', not info['missing_keys'] and not info['unexpected_keys'])
            state = model.state_dict()
            state.pop(next(iter(state)))
            torch.save({'params': state}, path)
            try:
                load_checkpoint(model, path)
            except ValueError as error:
                check('checkpoint_missing_rejected', 'missing_keys' in str(error))
            else:
                raise AssertionError('Missing checkpoint key accepted')
    a, c = np.zeros((16, 16, 3), np.float64), np.full((16, 16, 3), .1)
    check('identical_psnr_infinite', math.isinf(mse_psnr(a, a, 1)[1]))
    check('known_rgb_psnr_20', abs(evaluate(a, c, 'project_rgb_float')['psnr'] - 20) < 1e-12)
    check('identical_ssim_one', ssim(c, c, 1) == 1)
    expected_ssim = .0001 / (.01 + .0001)
    check('constant_ssim_closed_form', abs(ssim(a, c, 1) - expected_ssim) < 1e-12)
    colors = np.array([[[0, 0, 0], [255, 255, 255], [255, 0, 0], [0, 255, 0], [0, 0, 255]]], np.uint8)
    check('matlab_y8_fixed_colors', np.array_equal(matlab_y8(colors), [[16, 235, 81, 145, 41]]))
    check('png_round_even', np.array_equal(to_uint8(np.array([0, .5, 1.])), [0, 128, 255]))
    rng = np.random.default_rng(7)
    y = rng.random((24, 25))
    # Independent installed reference if available; does not control protocol.
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        report['ssim_external_reference'] = 'skimage unavailable; analytic fixtures only; MATLAB cross-check pending'
    else:
        z = np.clip(y + rng.normal(0, .03, y.shape), 0, 1)
        ref = structural_similarity(y, z, data_range=1, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
        check('ssim_independent_reference', abs(ssim(y, z, 1) - ref) < 1e-12)
    report['status'] = 'passed'
    report['attention_layers'] = layers
    report['trained_checkpoint_used'] = False
    write_json(output, report)
    print(f'PASS: {len(report["checks"])} checks; {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/m2_smoke/smoke.json')
    run(parser.parse_args().output)
