import io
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

CLASSES = ['AI Generated Art', 'Real Human Art', 'Real Shot Photograph']

FEATURE_NAMES = [
    'ViT Global AI Score',
    'ViT Center-Crop AI Score',
    'CNN Global ELA AI Prob',
    'CNN Center ELA AI Prob',
    'Global ELA Mean (Q90)',
    'Global ELA Std (Q90)',
    'Global ELA Q90/Q75 Ratio',
    'Native Patch ELA Mean',
    'Native Patch ELA Std',
    'Native Patch ELA P95',
    'Native Patch Q90/Q75 Ratio',
    'Luma Sensor Noise (MAD)',
    'Chroma Noise (Cb/Cr MAD)',
    'Chroma-to-Luma Ratio',
    'Bayer R-G Correlation',
    'Bayer G-B Correlation',
    'DCT 8x8 Blockiness',
    'Chroma 4:2:0 Subsampling',
    'HSV Saturation Mean',
    'HSV Saturation Std',
    'Gradient Texture Mean',
]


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


def extract_forensic_features(
    image_path: str,
    cnn_model,
    vit_model: ViTDetector | None = None,
    mnv3_model: MobileNetEmbedder | None = None,
):
    """Extract ViT, MobileNetV3, multi-scale ELA CNN, and sensor forensics."""
    with Image.open(image_path) as im:
        rgb = im.convert('RGB')

    w, h = rgb.size
    # Extract native-resolution center crops BEFORE downscaling global copy
    cw5, ch5 = min(w, 512), min(h, 512)
    c512 = rgb.crop(((w - cw5) // 2, (h - ch5) // 2, (w + cw5) // 2, (h + ch5) // 2))

    cw2, ch2 = min(w, 256), min(h, 256)
    c256 = rgb.crop(((w - cw2) // 2, (h - ch2) // 2, (w + cw2) // 2, (h + ch2) // 2))

    # Cap global ELA/ViT copy to 1024px max side to prevent 502 OOM spikes on 12-24MP photos
    if max(w, h) > 1024:
        rgb_global = rgb.copy()
        rgb_global.thumbnail((1024, 1024), Image.Resampling.BILINEAR)
    else:
        rgb_global = rgb

    mnv3_emb = mnv3_model.embed(rgb_global) if mnv3_model is not None else np.zeros(576, dtype=np.float32)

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
    ext2 = ela_patch.getextrema()
    md2 = max(ex[1] for ex in ext2)
    ela_patch_scaled = ImageEnhance.Brightness(ela_patch).enhance(255.0 / md2 if md2 else 1.0)
    arr_patch = np.array(ela_patch_scaled.resize((128, 128)), dtype=np.float32) / 255.0

    cnn_preds = cnn_model.predict(np.stack([arr_global, arr_patch], axis=0), verbose=0)
    p_glob = float(cnn_preds[0, 0])
    p_patch = float(cnn_preds[1, 0])

    p_arr = np.asarray(c256, dtype=np.float32)
    r, g, b = p_arr[:, :, 0], p_arr[:, :, 1], p_arr[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    cb = -0.1687 * r - 0.3313 * g + 0.5 * b
    cr = 0.5 * r - 0.4187 * g - 0.0813 * b

    l_lap = _laplacian_residual(lum)
    cb_lap = _laplacian_residual(cb)
    cr_lap = _laplacian_residual(cr)
    mad_l = float(np.median(np.abs(l_lap - np.median(l_lap))) / 0.6745)
    mad_c = float(0.5 * (np.median(np.abs(cb_lap)) + np.median(np.abs(cr_lap))) / 0.6745)

    rg_corr = _safe_corr(_laplacian_residual(r).ravel(), _laplacian_residual(g).ravel())
    gb_corr = _safe_corr(_laplacian_residual(g).ravel(), _laplacian_residual(b).ravel())
    blk = compute_blockiness_8x8(lum)
    csub = 0.5 * (compute_chroma_subsampling(cb) + compute_chroma_subsampling(cr))

    mx = np.max(p_arr, axis=2)
    mn = np.min(p_arr, axis=2)
    sat = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0.0)
    gx = np.abs(lum[:, 1:] - lum[:, :-1])
    gy = np.abs(lum[1:, :] - lum[:-1, :])
    grad = float(0.5 * (np.mean(gx) + np.mean(gy)))

    forensic_vec = np.array([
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
        mad_l,
        mad_c,
        mad_c / (mad_l + 0.5),
        rg_corr,
        gb_corr,
        blk,
        csub,
        float(np.mean(sat)),
        float(np.std(sat)),
        grad,
    ], dtype=np.float32)

    telemetry = {
        'vit_ai': round(v_glob * 100, 1),
        'ela_mean': round(p90_m, 2),
        'luma_noise': round(mad_l, 2),
        'chroma_noise': round(mad_c, 2),
        'bayer_corr': round(0.5 * (rg_corr + gb_corr), 3),
        'blockiness': round(blk, 3),
        'chroma_subsampling': round(csub, 3),
        'cnn_global_ai': round(p_glob * 100, 2),
        'cnn_patch_ai': round(p_patch * 100, 2),
    }

    return forensic_vec, mnv3_emb, telemetry, arr_global, ela_global_scaled
