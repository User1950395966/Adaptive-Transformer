"""Frozen metrics; official_y8 is a Python port pending MATLAB cross-check.

SSIM formula: Wang et al., IEEE TIP 2004, Gaussian 11x11 sigma 1.5,
population covariance, valid boundary. See pinned upstream MATLAB source
for the educational/research reference implementation and its notices.
"""
import numpy as np
from scipy.signal import convolve2d


def matlab_y8(rgb):
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[-1] != 3:
        raise ValueError('Y8 expects RGB uint8')
    y = 16 + rgb.astype(np.float64) @ np.array([65.481, 128.553, 24.966]) / 255
    return np.clip(np.floor(y + .5), 0, 255)


def mse_psnr(a, b, peak):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('Images must be finite and have equal shape')
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return mse, float('inf') if mse == 0 else float(10 * np.log10(peak ** 2 / mse))


def ssim(a, b, peak):
    if a.shape != b.shape or min(a.shape[:2]) < 11:
        raise ValueError('SSIM requires equal images of at least 11x11')
    if a.ndim == 3:
        return float(np.mean([ssim(a[..., c], b[..., c], peak) for c in range(a.shape[-1])]))
    a, b = a.astype(np.float64), b.astype(np.float64)
    axis = np.arange(-5, 6, dtype=np.float64)
    g = np.exp(-(axis[:, None] ** 2 + axis[None, :] ** 2) / (2 * 1.5 ** 2))
    g /= g.sum()
    mu_a, mu_b = convolve2d(a, g, mode='valid'), convolve2d(b, g, mode='valid')
    var_a = convolve2d(a * a, g, mode='valid') - mu_a ** 2
    var_b = convolve2d(b * b, g, mode='valid') - mu_b ** 2
    cov = convolve2d(a * b, g, mode='valid') - mu_a * mu_b
    c1, c2 = (.01 * peak) ** 2, (.03 * peak) ** 2
    return float(np.mean(((2 * mu_a * mu_b + c1) * (2 * cov + c2)) /
                         ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))))


def evaluate(a, b, protocol='official_y8'):
    if protocol == 'official_y8':
        a, b, peak = matlab_y8(a), matlab_y8(b), 255
    elif protocol == 'project_rgb_float':
        if a.ndim != 3 or a.shape[-1] != 3 or a.dtype.kind != 'f' or b.dtype.kind != 'f':
            raise ValueError('Continuous RGB expects floating point HWC images')
        if min(a.min(), b.min()) < 0 or max(a.max(), b.max()) > 1:
            raise ValueError('Continuous RGB expects [0,1]')
        peak = 1
    else:
        raise ValueError(f'Unknown protocol {protocol}')
    mse, psnr = mse_psnr(a, b, peak)
    return {'mse': mse, 'psnr': psnr, 'ssim': ssim(a, b, peak)}
