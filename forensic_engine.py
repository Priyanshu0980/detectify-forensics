import io
import json
import os
import threading
import numpy as np
from PIL import Image, ImageChops, ImageEnhance

try:
    from ai_edge_litert.interpreter import Interpreter as _LiteInterpreter
except ImportError:
    _LiteInterpreter = None

try:
    import onnxruntime as ort
except ImportError:
    ort = None

CLASSES = ['AI Generated', 'Real Art', 'Real Shot Photograph']

RAW_FEATURE_NAMES = [
    'ForensicsGuard Global',
    'ForensicsGuard Native Center',
    'ForensicsGuard Detail Crop',
    'ViT-Distilled Global AI',
    'ViT-Distilled Center AI',
    'CNN Global ELA AI Prob',
    'CNN Center ELA AI Prob',
    'Global ELA Mean (Q90)',
    'Global ELA Std (Q90)',
    'Global ELA Q90/Q75 Ratio',
    'Native Patch ELA Mean',
    'Native Patch ELA Std',
    'Native Patch ELA P95',
    'Native Patch Q90/Q75 Ratio',
    'Native Patch Q95/Q90 Ratio',
    'Luma Sensor Noise (MAD)',
    'Chroma Noise (Cb/Cr MAD)',
    'Chroma-to-Luma Ratio',
    'Multi-Patch Min Luma Noise',
    'Multi-Patch Noise CV',
    'Multi-Patch ELA CV',
    'Bayer R-G Correlation',
    'Bayer G-B Correlation',
    'CFA 2x2 Phase Asymmetry',
    'DCT 8x8 Blockiness',
    'Chroma 4:2:0 Subsampling',
    '2D FFT Low-Band Energy',
    '2D FFT Mid-Band Energy',
    '2D FFT High-Band Energy',
    'FFT Mid-to-High Slope',
    'FFT Periodic Peak Excess',
    'Painterly Flat Region Ratio',
    'Sharp Brush/Edge Ratio',
    'HSV Saturation Mean',
    'HSV Saturation Std',
    'HSV Saturation P90',
    'Gradient Texture Mean',
    'Palette Density (4-bit RGB)',
]

FEATURE_NAMES = RAW_FEATURE_NAMES + [
    'Guard Native Min',
    'Guard Native Max',
    'Guard Overall Max',
    'Guard Mean Score',
    'ViT-Distilled Mean',
    'Blended Transformer AI Score',
    'Chroma Noise x Guard Score',
    'Unblocked x Guard Score',
]

_ELA_LOG_COLS = (7, 8, 9, 10, 11, 12, 13, 14)
_PHO_FEATURE_IDX = [
    0, 1, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14,
    15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 38, 39, 40, 41, 42, 43, 44, 45,
]
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def _get_tflite_interpreter_cls():
    if _LiteInterpreter is not None:
        return _LiteInterpreter
    import tensorflow as tf
    return tf.lite.Interpreter


class LiteCNNModel:
    """Thread-safe TFLite wrapper providing softmax predictions and conv2d activations."""

    def __init__(self, tflite_path: str):
        interpreter_cls = _get_tflite_interpreter_cls()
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


class MobileNetEmbedder:
    """Thread-safe TFLite MobileNetV3Small semantic embedder (576-d)."""

    def __init__(self, tflite_path: str):
        interpreter_cls = _get_tflite_interpreter_cls()
        self._lock = threading.Lock()
        self._interpreter = interpreter_cls(model_path=tflite_path)
        self._interpreter.allocate_tensors()
        self._in_idx = self._interpreter.get_input_details()[0]['index']
        self._out_idx = self._interpreter.get_output_details()[0]['index']

    def embed(self, pil_rgb: Image.Image) -> np.ndarray:
        im224 = pil_rgb.resize((224, 224), Image.Resampling.BILINEAR)
        arr224 = np.asarray(im224, dtype=np.float32)[np.newaxis, ...]
        with self._lock:
            self._interpreter.set_tensor(self._in_idx, arr224)
            self._interpreter.invoke()
            return self._interpreter.get_tensor(self._out_idx)[0].copy()


class ViTDetector:
    """Thread-safe ONNX Runtime wrapper for distilled ViT AI-vs-Real detector."""

    def __init__(self, onnx_path: str):
        if ort is None:
            raise RuntimeError('onnxruntime is not installed')
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._lock = threading.Lock()
        self._sess = ort.InferenceSession(onnx_path, opts, providers=['CPUExecutionProvider'])
        self._in_name = self._sess.get_inputs()[0].name

    def predict_ai_prob(self, pil_rgb: Image.Image) -> float:
        im224 = pil_rgb.resize((224, 224), Image.Resampling.BILINEAR)
        arr = np.asarray(im224, dtype=np.float32) / 127.5 - 1.0
        nchw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
        with self._lock:
            logits = self._sess.run(None, {self._in_name: nchw})[0][0]
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        return float(probs[0])


class ForensicsGuardDetector:
    """Thread-safe ONNX Runtime wrapper for DINOv2-Small AI-image forensics detector."""

    def __init__(self, onnx_path: str, temperature: float = 1.3757):
        if ort is None:
            raise RuntimeError('onnxruntime is not installed')
        cal_path = os.path.join(os.path.dirname(onnx_path), 'calibration.json')
        if os.path.exists(cal_path):
            with open(cal_path, 'r', encoding='utf-8') as fp:
                temperature = float(json.load(fp).get('temperature', temperature))
        self._temperature = temperature
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._lock = threading.Lock()
        self._sess = ort.InferenceSession(onnx_path, opts, providers=['CPUExecutionProvider'])
        self._in_name = self._sess.get_inputs()[0].name

    def _predict_224(self, crop_224: Image.Image) -> float:
        arr = (np.asarray(crop_224, dtype=np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
        nchw = np.transpose(arr, (2, 0, 1))[np.newaxis, ...]
        with self._lock:
            logits = self._sess.run(None, {self._in_name: nchw})[0][0] / self._temperature
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        return float(probs[0])

    @staticmethod
    def _highest_detail_crop224(rgb_full: Image.Image) -> Image.Image:
        w, h = rgb_full.size
        if w <= 224 or h <= 224:
            cw, ch = min(w, 224), min(h, 224)
            crop = rgb_full.crop(((w - cw) // 2, (h - ch) // 2, (w + cw) // 2, (h + ch) // 2))
            return crop.resize((224, 224), Image.Resampling.BICUBIC)

        anchors = [
            ((w - 224) // 2, (h - 224) // 2),
            (w // 4 - 112, h // 4 - 112),
            (3 * w // 4 - 112, h // 4 - 112),
            (w // 4 - 112, 3 * h // 4 - 112),
            (3 * w // 4 - 112, 3 * h // 4 - 112),
        ]
        best_crop = None
        best_score = -1.0
        for x0, y0 in anchors:
            x0 = max(0, min(w - 224, x0))
            y0 = max(0, min(h - 224, y0))
            cand = rgb_full.crop((x0, y0, x0 + 224, y0 + 224))
            gray = np.asarray(cand.convert('L'), dtype=np.float32)
            score = float(np.std(gray[1:-1, 1:-1] - gray[:-2, 1:-1]) + np.std(gray[1:-1, 1:-1] - gray[1:-1, :-2]))
            if score > best_score:
                best_score = score
                best_crop = cand
        return best_crop

    def predict_multiview(self, rgb_global: Image.Image, rgb_full: Image.Image) -> tuple[float, float, float]:
        w, h = rgb_global.size
        if w <= h:
            nw, nh = 256, max(224, int(round(h * 256 / max(w, 1))))
        else:
            nh, nw = 256, max(224, int(round(w * 256 / max(h, 1))))
        resized = rgb_global.resize((nw, nh), Image.Resampling.BICUBIC)
        left, top = (nw - 224) // 2, (nh - 224) // 2
        t_glob = self._predict_224(resized.crop((left, top, left + 224, top + 224)))

        fw, fh = rgb_full.size
        if fw >= 224 and fh >= 224:
            c224 = rgb_full.crop(((fw - 224) // 2, (fh - 224) // 2, (fw + 224) // 2, (fh + 224) // 2))
        else:
            c224 = rgb_full.resize((224, 224), Image.Resampling.BICUBIC)
        t_nat = self._predict_224(c224)
        t_det = self._predict_224(self._highest_detail_crop224(rgb_full)) if max(fw, fh) > 360 else t_nat
        return t_glob, t_nat, t_det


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


def _patch_noise_stats(patch_rgb: Image.Image) -> tuple[float, float, float, float, float, float, float]:
    p_arr = np.asarray(patch_rgb, dtype=np.float32)
    r, g, b = p_arr[:, :, 0], p_arr[:, :, 1], p_arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.1687 * r - 0.3313 * g + 0.5 * b
    cr = 0.5 * r - 0.4187 * g - 0.0813 * b

    l_lap = _laplacian_residual(lum)
    cb_lap = _laplacian_residual(cb)
    cr_lap = _laplacian_residual(cr)
    mad_l = float(np.median(np.abs(l_lap - np.median(l_lap))) / 0.6745)
    mad_c = float(0.5 * (np.median(np.abs(cb_lap)) + np.median(np.abs(cr_lap))) / 0.6745)

    g_lap = _laplacian_residual(g)
    rg_corr = _safe_corr(_laplacian_residual(r).ravel(), g_lap.ravel())
    gb_corr = _safe_corr(g_lap.ravel(), _laplacian_residual(b).ravel())

    g00 = np.mean(np.abs(g_lap[0::2, 0::2]))
    g01 = np.mean(np.abs(g_lap[0::2, 1::2]))
    g10 = np.mean(np.abs(g_lap[1::2, 0::2]))
    g11 = np.mean(np.abs(g_lap[1::2, 1::2]))
    g_mean_abs = 0.25 * (g00 + g01 + g10 + g11) + 1e-5
    cfa_asym = float((abs(g00 - g01) + abs(g10 - g11) + abs(g00 - g10)) / (3.0 * g_mean_abs))

    blk = compute_blockiness_8x8(lum)
    csub = 0.5 * (compute_chroma_subsampling(cb) + compute_chroma_subsampling(cr))
    return mad_l, mad_c, rg_corr, gb_corr, cfa_asym, blk, csub


def _fft_spectral_features(c512: Image.Image) -> tuple[float, float, float, float]:
    gray = np.asarray(c512.convert('L'), dtype=np.float32)
    h, w = gray.shape
    if h < 64 or w < 64:
        return 0.0, 0.0, 0.0, 0.0

    residual = gray[1:-1, 1:-1] - (
        gray[:-2, :-2] + gray[:-2, 1:-1] + gray[:-2, 2:]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
        + gray[2:, :-2] + gray[2:, 1:-1] + gray[2:, 2:]
    ) / 8.0
    rh, rw = residual.shape
    window = np.outer(np.hanning(rh), np.hanning(rw)).astype(np.float32)
    mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(residual * window))))

    yy, xx = np.ogrid[:rh, :rw]
    cy, cx = rh / 2.0, rw / 2.0
    rad = np.sqrt(((yy - cy) / (rh / 2.0)) ** 2 + ((xx - cx) / (rw / 2.0)) ** 2)
    low = float(np.mean(mag[(rad >= 0.05) & (rad < 0.25)]))
    mid = float(np.mean(mag[(rad >= 0.25) & (rad < 0.55)]))
    high = float(np.mean(mag[(rad >= 0.55) & (rad <= 0.95)]))
    high_mid = mag[(rad >= 0.25) & (rad <= 0.95)]
    peak_ex = float((np.percentile(high_mid, 99.9) - np.median(high_mid)) / (np.std(high_mid) + 1e-5))
    return low, mid, high, peak_ex


def extract_forensic_features(
    image_path: str,
    cnn_model,
    vit_model: ViTDetector | None = None,
    mnv3_model: MobileNetEmbedder | None = None,
    guard_model: ForensicsGuardDetector | None = None,
):
    """Extract ForensicsGuard DINOv2, ViT-Distilled, MobileNetV3, ELA-CNN, CFA, and 2D FFT forensics."""
    with Image.open(image_path) as im:
        rgb = im.convert('RGB')

    w, h = rgb.size
    cw5, ch5 = min(w, 512), min(h, 512)
    c512 = rgb.crop(((w - cw5) // 2, (h - ch5) // 2, (w + cw5) // 2, (h + ch5) // 2))

    cw2, ch2 = min(w, 256), min(h, 256)
    c256 = rgb.crop(((w - cw2) // 2, (h - ch2) // 2, (w + cw2) // 2, (h + ch2) // 2))

    patches = [c256]
    if w >= 512 and h >= 512:
        patches.extend([
            rgb.crop((0, 0, 256, 256)),
            rgb.crop((w - 256, h - 256, w, h)),
            rgb.crop((w - 256, 0, w, 256)),
        ])

    if max(w, h) > 1024:
        rgb_global = rgb.copy()
        rgb_global.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
    else:
        rgb_global = rgb

    mnv3_emb = mnv3_model.embed(rgb_global) if mnv3_model is not None else np.zeros(576, dtype=np.float32)

    if guard_model is not None:
        t_glob, t_nat, t_det = guard_model.predict_multiview(rgb_global, rgb)
    else:
        t_glob, t_nat, t_det = 0.5, 0.5, 0.5

    if vit_model is not None:
        v_glob = vit_model.predict_ai_prob(rgb_global)
        v_crop = vit_model.predict_ai_prob(c512)
    else:
        v_glob, v_crop = 0.5, 0.5

    ela_global, g90_m, g90_s, _ = compute_jpeg_diff(rgb_global, 90)
    _, g75_m, _, _ = compute_jpeg_diff(rgb_global, 75)
    ext = ela_global.getextrema()
    max_d = max(ex[1] for ex in ext)
    ela_global_scaled = ImageEnhance.Brightness(ela_global).enhance(255.0 / max_d if max_d else 1.0)
    arr_global = np.array(ela_global_scaled.resize((128, 128)), dtype=np.float32) / 255.0

    ela_patch, p90_m, p90_s, p90_95 = compute_jpeg_diff(c256, 90)
    _, p75_m, _, _ = compute_jpeg_diff(c256, 75)
    _, p95_m, _, _ = compute_jpeg_diff(c256, 95)
    ext2 = ela_patch.getextrema()
    md2 = max(ex[1] for ex in ext2)
    ela_patch_scaled = ImageEnhance.Brightness(ela_patch).enhance(255.0 / md2 if md2 else 1.0)
    arr_patch = np.array(ela_patch_scaled.resize((128, 128)), dtype=np.float32) / 255.0

    cnn_preds = cnn_model.predict(np.stack([arr_global, arr_patch], axis=0), verbose=0)
    p_glob = float(cnn_preds[0, 0])
    p_patch = float(cnn_preds[1, 0])

    mad_l, mad_c, rg_corr, gb_corr, cfa_asym, blk, csub = _patch_noise_stats(c256)
    p_mads, p_elas = [], []
    for pt in patches:
        ml, _, _, _, _, _, _ = _patch_noise_stats(pt)
        _, em, _, _ = compute_jpeg_diff(pt, 90)
        p_mads.append(ml)
        p_elas.append(em)
    mad_min = float(np.min(p_mads))
    mad_cv = float(np.std(p_mads) / (np.mean(p_mads) + 0.5))
    ela_cv = float(np.std(p_elas) / (np.mean(p_elas) + 0.2))

    fft_low, fft_mid, fft_high, fft_peak = _fft_spectral_features(c512)

    g_arr = np.asarray(rgb_global.resize((256, 256), Image.Resampling.BILINEAR), dtype=np.float32)
    glum = 0.299 * g_arr[:, :, 0] + 0.587 * g_arr[:, :, 1] + 0.114 * g_arr[:, :, 2]
    gg = 0.5 * (np.abs(glum[1:, 1:] - glum[1:, :-1]) + np.abs(glum[1:, 1:] - glum[:-1, 1:]))
    flat_frac = float(np.mean(gg < 2.5))
    sharp_frac = float(np.mean(gg > 25.0))

    mx = np.max(g_arr, axis=2)
    mn = np.min(g_arr, axis=2)
    sat = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0.0)
    sat_mean = float(np.mean(sat))
    sat_std = float(np.std(sat))
    sat_p90 = float(np.percentile(sat, 90))
    grad = float(np.mean(gg))

    q = g_arr.astype(np.int32) // 16
    codes = q[:, :, 0] * 256 + q[:, :, 1] * 16 + q[:, :, 2]
    uniq_colors = float(len(np.unique(codes)) / 4096.0)

    forensic_vec = np.array([
        t_glob,
        t_nat,
        t_det,
        v_glob,
        v_crop,
        p_glob,
        p_patch,
        g90_m,
        g90_s,
        g90_m / (g75_m + 1e-4),
        p90_m,
        p90_s,
        p90_95,
        p90_m / (p75_m + 1e-4),
        p95_m / (p90_m + 1e-4),
        mad_l,
        mad_c,
        mad_c / (mad_l + 0.5),
        mad_min,
        mad_cv,
        ela_cv,
        rg_corr,
        gb_corr,
        cfa_asym,
        blk,
        csub,
        fft_low,
        fft_mid,
        fft_high,
        fft_mid - fft_high,
        fft_peak,
        flat_frac,
        sharp_frac,
        sat_mean,
        sat_std,
        sat_p90,
        grad,
        uniq_colors,
    ], dtype=np.float32)

    guard_avg = (t_glob + t_nat + t_det) / 3.0
    telemetry = {
        'vit_ai': round(guard_avg * 100, 1),
        'guard_native_ai': round(max(t_nat, t_det) * 100, 1),
        'ela_mean': round(p90_m, 2),
        'luma_noise': round(mad_l, 2),
        'chroma_noise': round(mad_c, 2),
        'bayer_corr': round(0.5 * (rg_corr + gb_corr), 3),
        'cfa_asym': round(cfa_asym, 4),
        'blockiness': round(blk, 3),
        'chroma_subsampling': round(csub, 3),
        'fft_peak': round(fft_peak, 2),
        'cnn_global_ai': round(p_glob * 100, 2),
        'cnn_patch_ai': round(p_patch * 100, 2),
    }

    return forensic_vec, mnv3_emb, telemetry, arr_global, ela_global_scaled


def build_classifier_features(raw_feats: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Stabilize heavy-tailed ELA scales and compute multi-crop transformer interaction features."""
    f = np.asarray(raw_feats, dtype=np.float32).copy()
    if f.ndim == 1:
        f = f[np.newaxis, :]

    for col in _ELA_LOG_COLS:
        f[:, col] = np.log1p(np.clip(f[:, col], 0.0, 200.0))

    t_glob, t_nat, t_det = f[:, 0:1], f[:, 1:2], f[:, 2:3]
    t_nat_min = np.minimum(t_nat, t_det)
    t_nat_max = np.maximum(t_nat, t_det)
    t_all_max = np.maximum(t_glob, t_nat_max)
    t_all_mean = (t_glob + t_nat + t_det) / 3.0
    v_mean = 0.5 * (f[:, 3:4] + f[:, 4:5])
    det_comb = 0.40 * t_all_mean + 0.35 * t_nat_max + 0.25 * v_mean
    chroma_x_t = f[:, 16:17] * t_nat_max
    no_blk_x_t = t_nat_max / (f[:, 24:25] + 0.1)

    f_aug = np.hstack([f, t_nat_min, t_nat_max, t_all_max, t_all_mean, v_mean, det_comb, chroma_x_t, no_blk_x_t])
    f_pho = f_aug[:, _PHO_FEATURE_IDX]
    return f_aug, f_pho


def predict_hybrid_bundle(hybrid_bundle: dict, raw_vec: np.ndarray, mnv3_emb: np.ndarray) -> np.ndarray:
    """Run stacked specialist inference (or legacy PCA fallback) on a single sample."""
    if 'ap_clf' in hybrid_bundle:
        f_aug, f_pho = build_classifier_features(raw_vec)
        emb = np.asarray(mnv3_emb, dtype=np.float32).reshape(1, -1)
        emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-6)

        p_art = hybrid_bundle['ap_clf'].predict_proba(emb_norm)[:, 1:2]
        p_ai = hybrid_bundle['ai_clf'].predict_proba(f_aug)[:, 1:2]
        p_ai_pho = hybrid_bundle['ai_pho'].predict_proba(f_pho)[:, 1:2]
        emb_pca = hybrid_bundle['pca'].transform(emb_norm)

        x_meta = np.hstack([f_aug, p_art, p_ai, p_ai_pho, emb_pca])
        return hybrid_bundle['meta'].predict_proba(x_meta)[0]

    clf = hybrid_bundle['classifier']
    pca = hybrid_bundle.get('pca')
    if pca is not None:
        emb_pca = pca.transform(np.asarray(mnv3_emb, dtype=np.float32).reshape(1, -1))
        model_input = np.hstack([raw_vec.reshape(1, -1), emb_pca])
    else:
        model_input = raw_vec.reshape(1, -1)
    return clf.predict_proba(model_input)[0]
