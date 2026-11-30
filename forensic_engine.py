import io
import os
import threading
import numpy as np
from PIL import Image, ImageChops, ImageEnhance

try:
    from ai_edge_litert.interpreter import Interpreter as _LiteInterpreter
except ImportError:
    _LiteInterpreter = None


class LiteCNNModel:
    """Thread-safe TFLite wrapper providing softmax predictions and conv2d activations."""

    def __init__(self, tflite_path: str):
        interpreter_cls = _LiteInterpreter
        if interpreter_cls is None:
            import tensorflow as tf
            interpreter_cls = tf.lite.Interpreter

        self._lock = threading.Lock()
        self._interpreter = interpreter_cls(model_path=tflite_path)
        self._interpreter.allocate_tensors()
        self._in_idx = self._interpreter.get_input_details()[0]['index']

        out_details = self._interpreter.get_output_details()
        self._prob_idx = next(d['index'] for d in out_details if len(d['shape']) == 2)
        self._feat_idx = next(d['index'] for d in out_details if len(d['shape']) == 4)

    def predict(self, batch: np.ndarray, verbose: int = 0) -> np.ndarray:
        arr = np.asarray(batch, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        results = []
        with self._lock:
            for i in range(arr.shape[0]):
                self._interpreter.set_tensor(self._in_idx, arr[i:i + 1])
                self._interpreter.invoke()
                results.append(self._interpreter.get_tensor(self._prob_idx)[0].copy())
        return np.stack(results, axis=0)

    def extract_conv2d(self, image_array: np.ndarray) -> np.ndarray:
        arr = np.asarray(image_array, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[np.newaxis, ...]
        with self._lock:
            self._interpreter.set_tensor(self._in_idx, arr[:1])
            self._interpreter.invoke()
            return self._interpreter.get_tensor(self._feat_idx)[0].copy()

CLASSES = ['AI Generated Art', 'Real Human Art', 'Real Shot Photograph']

FEATURE_NAMES = [
    'Global CNN AI Prob',
    'Global CNN Real Prob',
    'Global ELA Mean (Q90)',
    'Global ELA Std (Q90)',
    'Global ELA Mean (Q75)',
    'Global ELA Q90/Q75 Ratio',
    'Patch CNN AI Mean',
    'Patch CNN AI Std',
    'Native Patch ELA Mean',
    'Native Patch ELA Variance',
    'Native Patch ELA Std',
    'Native Patch ELA P95',
    'Native Patch Q90/Q75 Ratio',
    'Luma Sensor Noise (MAD)',
    'Chroma Noise (Cb/Cr MAD)',
    'Chroma-to-Luma Ratio',
    'SRM 3rd-Order Residual',
    'Flat-Region Noise',
    'Edge-Region Noise',
    'Flat/Edge Noise Ratio',
    'Bayer R-G Correlation',
    'Bayer G-B Correlation',
    'Bayer R-B Correlation',
    'DCT 8x8 Blockiness',
    'Chroma 4:2:0 Subsampling',
    'Gradient Texture Mean',
    'Gradient Texture Std',
    'HSV Saturation Mean',
    'HSV Saturation Std',
    'FFT High/Mid Energy',
    'FFT Mid/Low Energy',
]


def get_native_crops(rgb: Image.Image, crop_size: int = 256) -> list[Image.Image]:
    w, h = rgb.size
    cw, ch = min(w, crop_size), min(h, crop_size)
    if w <= crop_size and h <= crop_size:
        return [rgb]
    cx, cy = (w - cw) // 2, (h - ch) // 2
    coords = [
        (cx, cy),
        (0, 0),
        (w - cw, 0),
        (0, h - ch),
        (w - cw, h - ch),
    ]
    return [rgb.crop((x, y, x + cw, y + ch)) for x, y in coords]


def compute_jpeg_diff(pil_img: Image.Image, quality: int):
    buf = io.BytesIO()
    pil_img.save(buf, 'JPEG', quality=quality)
    buf.seek(0)
    with Image.open(buf) as comp:
        diff = ImageChops.difference(pil_img, comp)
    arr = np.asarray(diff, dtype=np.float32)
    return diff, float(np.mean(arr)), float(np.std(arr)), float(np.percentile(arr, 95))


def compute_blockiness_8x8(lum: np.ndarray) -> float:
    h, w = lum.shape
    if h < 24 or w < 24:
        return 1.0
    dx = np.abs(lum[:, 1:] - lum[:, :-1])
    dy = np.abs(lum[1:, :] - lum[:-1, :])
    bx_idx = np.arange(7, dx.shape[1], 8)
    by_idx = np.arange(7, dy.shape[0], 8)
    ix_mask = np.ones(dx.shape[1], dtype=bool)
    ix_mask[bx_idx] = False
    iy_mask = np.ones(dy.shape[0], dtype=bool)
    iy_mask[by_idx] = False
    b_mean = 0.5 * (np.mean(dx[:, bx_idx]) + np.mean(dy[by_idx, :]))
    i_mean = 0.5 * (np.mean(dx[:, ix_mask]) + np.mean(dy[iy_mask, :])) + 1e-5
    return float(b_mean / i_mean)


def compute_chroma_subsampling(ch: np.ndarray) -> float:
    if ch.shape[0] < 8 or ch.shape[1] < 8:
        return 1.0
    even_dx = np.mean(np.abs(ch[:, 0:-1:2] - ch[:, 1::2]))
    odd_dx = np.mean(np.abs(ch[:, 1:-1:2] - ch[:, 2::2])) + 1e-5
    return float(even_dx / odd_dx)


def _laplacian_residual(ch: np.ndarray) -> np.ndarray:
    return (
        -4.0 * ch[1:-1, 1:-1]
        + ch[:-2, 1:-1]
        + ch[2:, 1:-1]
        + ch[1:-1, :-2]
        + ch[1:-1, 2:]
    )


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if np.std(a) < 1e-5 or np.std(b) < 1e-5:
        return 0.0
    val = float(np.corrcoef(a, b)[0, 1])
    return 0.0 if np.isnan(val) else val


def extract_forensic_features(image_path: str, cnn_model) -> tuple[np.ndarray, dict, np.ndarray, Image.Image]:
    """Extract multi-scale ELA + CNN + sensor/spectral forensics.

    Returns:
        (feature_vector, telemetry_dict, global_normalized_ela_array, global_ela_pil)
    """
    with Image.open(image_path) as im:
        rgb = im.convert('RGB')

    ela_global, g90_m, g90_s, _ = compute_jpeg_diff(rgb, 90)
    _, g75_m, _, _ = compute_jpeg_diff(rgb, 75)

    ext = ela_global.getextrema()
    max_d = max(ex[1] for ex in ext)
    ela_global_scaled = ImageEnhance.Brightness(ela_global).enhance(255.0 / max_d if max_d else 1.0)
    arr_global = np.array(ela_global_scaled.resize((128, 128)), dtype=np.float32) / 255.0

    crops = get_native_crops(rgb, 256)
    cnn_batch = [arr_global]
    p90_means, p90_stds, p90_p95s, p75_means = [], [], [], []
    luma_noises, chroma_noises, flat_noises, edge_noises = [], [], [], []
    rg_corrs, gb_corrs, rb_corrs = [], [], []
    block_ratios, chroma_subs, hf_ratios, mid_ratios = [], [], [], []
    grads, grad_stds, sats, sat_stds, srm_h_vals = [], [], [], [], []

    for patch in crops:
        diff90, m90, s90, q95 = compute_jpeg_diff(patch, 90)
        _, m75, _, _ = compute_jpeg_diff(patch, 75)
        p90_means.append(m90)
        p90_stds.append(s90)
        p90_p95s.append(q95)
        p75_means.append(m75)

        d_ext = diff90.getextrema()
        d_max = max(ex[1] for ex in d_ext)
        d_scaled = ImageEnhance.Brightness(diff90).enhance(255.0 / d_max if d_max else 1.0)
        d_cnn = np.array(d_scaled.resize((128, 128)), dtype=np.float32) / 255.0
        cnn_batch.append(d_cnn)

        p_arr = np.asarray(patch, dtype=np.float32)
        r, g, b = p_arr[:, :, 0], p_arr[:, :, 1], p_arr[:, :, 2]
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        cb = -0.1687 * r - 0.3313 * g + 0.5 * b
        cr = 0.5 * r - 0.4187 * g - 0.0813 * b

        srm3 = lum[:, 3:] - 3.0 * lum[:, 2:-1] + 3.0 * lum[:, 1:-2] - lum[:, :-3]
        srm_h_vals.append(float(np.median(np.abs(srm3)) / 0.6745))

        l_lap = _laplacian_residual(lum)
        cb_lap = _laplacian_residual(cb)
        cr_lap = _laplacian_residual(cr)
        mad_l = float(np.median(np.abs(l_lap - np.median(l_lap))) / 0.6745)
        mad_c = float(0.5 * (np.median(np.abs(cb_lap)) + np.median(np.abs(cr_lap))) / 0.6745)
        luma_noises.append(mad_l)
        chroma_noises.append(mad_c)

        gx = np.abs(lum[:, 1:] - lum[:, :-1])
        gy = np.abs(lum[1:, :] - lum[:-1, :])
        gmag = 0.5 * (gx[:-1, :] + gy[:, :-1])
        mh = min(gmag.shape[0], l_lap.shape[0])
        mw = min(gmag.shape[1], l_lap.shape[1])
        gm_c = gmag[:mh, :mw]
        ll_c = np.abs(l_lap[:mh, :mw])
        q30 = np.percentile(gm_c, 30)
        q70 = np.percentile(gm_c, 70)
        flat_noises.append(float(np.mean(ll_c[gm_c <= q30])) if np.any(gm_c <= q30) else mad_l)
        edge_noises.append(float(np.mean(ll_c[gm_c >= q70])) if np.any(gm_c >= q70) else mad_l)

        r_lap = _laplacian_residual(r).ravel()
        g_lap = _laplacian_residual(g).ravel()
        b_lap = _laplacian_residual(b).ravel()
        rg_corrs.append(_safe_corr(r_lap, g_lap))
        gb_corrs.append(_safe_corr(g_lap, b_lap))
        rb_corrs.append(_safe_corr(r_lap, b_lap))

        block_ratios.append(compute_blockiness_8x8(lum))
        chroma_subs.append(0.5 * (compute_chroma_subsampling(cb) + compute_chroma_subsampling(cr)))

        grads.append(float(np.mean(gmag)))
        grad_stds.append(float(np.std(gmag)))

        mx = np.max(p_arr, axis=2)
        mn = np.min(p_arr, axis=2)
        sat = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0.0)
        sats.append(float(np.mean(sat)))
        sat_stds.append(float(np.std(sat)))

        s = min(p_arr.shape[0], p_arr.shape[1], 128)
        lum_s = lum[:s, :s] - np.mean(lum[:s, :s])
        fft = np.abs(np.fft.fftshift(np.fft.fft2(lum_s)))
        yy, xx = np.ogrid[:s, :s]
        rr = np.sqrt((yy - s // 2) ** 2 + (xx - s // 2) ** 2)
        low_e = float(np.mean(fft[(rr >= 2) & (rr < s * 0.1)]) + 1e-6)
        mid_e = float(np.mean(fft[(rr >= s * 0.1) & (rr < s * 0.25)]) + 1e-6)
        hi_e = float(np.mean(fft[(rr >= s * 0.35) & (rr < s * 0.49)]) + 1e-6)
        hf_ratios.append(hi_e / mid_e)
        mid_ratios.append(mid_e / low_e)

    cnn_preds = cnn_model.predict(np.stack(cnn_batch, axis=0), verbose=0)
    pred_g = cnn_preds[0]
    patch_ai_probs = cnn_preds[1:, 0]

    feats = np.array([
        float(pred_g[0]),
        float(pred_g[1]),
        g90_m,
        g90_s,
        g75_m,
        g90_m / (g75_m + 1e-4),
        float(np.mean(patch_ai_probs)),
        float(np.std(patch_ai_probs)),
        float(np.mean(p90_means)),
        float(np.std(p90_means)),
        float(np.mean(p90_stds)),
        float(np.mean(p90_p95s)),
        float(np.mean(p90_means) / (np.mean(p75_means) + 1e-4)),
        float(np.mean(luma_noises)),
        float(np.mean(chroma_noises)),
        float(np.mean(chroma_noises) / (np.mean(luma_noises) + 0.5)),
        float(np.mean(srm_h_vals)),
        float(np.mean(flat_noises)),
        float(np.mean(edge_noises)),
        float(np.mean(flat_noises) / (np.mean(edge_noises) + 0.5)),
        float(np.mean(rg_corrs)),
        float(np.mean(gb_corrs)),
        float(np.mean(rb_corrs)),
        float(np.mean(block_ratios)),
        float(np.mean(chroma_subs)),
        float(np.mean(grads)),
        float(np.mean(grad_stds)),
        float(np.mean(sats)),
        float(np.mean(sat_stds)),
        float(np.mean(hf_ratios)),
        float(np.mean(mid_ratios)),
    ], dtype=np.float32)

    telemetry = {
        'ela_mean': round(float(np.mean(p90_means)), 2),
        'luma_noise': round(float(np.mean(luma_noises)), 2),
        'chroma_noise': round(float(np.mean(chroma_noises)), 2),
        'bayer_corr': round(float(0.5 * (np.mean(rg_corrs) + np.mean(gb_corrs))), 3),
        'blockiness': round(float(np.mean(block_ratios)), 3),
        'chroma_subsampling': round(float(np.mean(chroma_subs)), 3),
        'spectral_hf': round(float(np.mean(hf_ratios)), 3),
        'cnn_global_ai': round(float(pred_g[0]) * 100, 2),
        'cnn_patch_ai': round(float(np.mean(patch_ai_probs)) * 100, 2),
    }

    return feats, telemetry, arr_global, ela_global_scaled
