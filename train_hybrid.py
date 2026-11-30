import argparse
import glob
import json
import os
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from forensic_engine import (
    CLASSES,
    FEATURE_NAMES,
    ForensicsGuardDetector,
    LiteCNNModel,
    MobileNetEmbedder,
    ViTDetector,
    build_classifier_features,
    extract_forensic_features,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TFLITE_PATH = os.path.join(BASE_DIR, 'model_ai_artbench_lite.tflite')
MNV3_PATH = os.path.join(BASE_DIR, 'models', 'mobilenetv3_embed.tflite')
VIT_ONNX_PATH = os.path.join(BASE_DIR, 'models', 'ai_detect_distilled', 'onnx', 'model_quantized.onnx')
GUARD_ONNX_PATH = os.path.join(BASE_DIR, 'models', 'forensics_guard_tiny', 'model.onnx')
HYBRID_MODEL_PATH = os.path.join(BASE_DIR, 'model_hybrid_forensic.joblib')
METRICS_PATH = os.path.join(BASE_DIR, 'metrics.json')
STATIC_DIR = os.path.join(BASE_DIR, 'static')

THEME_BG = '#090f1e'
THEME_PANEL = '#0f172a'
THEME_BORDER = '#334155'
THEME_TEXT = '#f8fafc'
THEME_MUTED = '#94a3b8'
CYAN = '#38bdf8'
EMERALD = '#34d399'
VIOLET = '#a78bfa'
AMBER = '#fbbf24'

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Roboto', 'DejaVu Sans', 'Arial'],
    'axes.edgecolor': THEME_BORDER,
    'axes.labelcolor': THEME_TEXT,
    'xtick.color': THEME_MUTED,
    'ytick.color': THEME_MUTED,
    'text.color': THEME_TEXT,
    'figure.facecolor': THEME_BG,
    'axes.facecolor': THEME_PANEL,
})


def _make_ap_base():
    return LogisticRegression(C=3.0, max_iter=1000, class_weight='balanced')


def _make_ai_base():
    return VotingClassifier(
        estimators=[
            ('lr', Pipeline([('sc', StandardScaler()), ('lr', LogisticRegression(C=0.6, max_iter=1000, class_weight='balanced'))])),
            ('hgb', HistGradientBoostingClassifier(max_iter=140, max_depth=3, learning_rate=0.05, l2_regularization=1.5, random_state=42)),
            ('et', ExtraTreesClassifier(n_estimators=250, min_samples_leaf=2, class_weight='balanced', random_state=42)),
        ],
        voting='soft',
        weights=[1, 2, 2],
    )


def _make_pho_base():
    return VotingClassifier(
        estimators=[
            ('lr', Pipeline([('sc', StandardScaler()), ('lr', LogisticRegression(C=0.5, max_iter=1000, class_weight='balanced'))])),
            ('mlp', Pipeline([('sc', StandardScaler()), ('mlp', MLPClassifier(hidden_layer_sizes=(32, 16), alpha=2.5, max_iter=1000, random_state=42))])),
            ('et', ExtraTreesClassifier(n_estimators=250, min_samples_leaf=2, class_weight='balanced', random_state=42)),
            ('hgb', HistGradientBoostingClassifier(max_iter=120, max_depth=3, learning_rate=0.05, l2_regularization=2.0, random_state=42)),
        ],
        voting='soft',
        weights=[2, 2, 2, 2],
    )


def _make_meta():
    return VotingClassifier(
        estimators=[
            ('lr', Pipeline([('sc', StandardScaler()), ('lr', LogisticRegression(C=0.5, max_iter=1000, class_weight='balanced'))])),
            ('mlp', Pipeline([('sc', StandardScaler()), ('mlp', MLPClassifier(hidden_layer_sizes=(64, 32), alpha=2.5, max_iter=1000, random_state=42))])),
            ('et', ExtraTreesClassifier(n_estimators=350, min_samples_leaf=2, class_weight='balanced', random_state=42)),
            ('hgb', HistGradientBoostingClassifier(max_iter=160, max_depth=3, learning_rate=0.05, l2_regularization=1.5, random_state=42)),
        ],
        voting='soft',
        weights=[2, 2, 2, 3],
    )


def fit_stacked_ensemble(F_raw: np.ndarray, E: np.ndarray, y: np.ndarray) -> dict:
    """Fit the calibrated multi-expert stacked bundle on (F_raw, E, y)."""
    f_aug, f_pho = build_classifier_features(F_raw)
    e_norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-6)

    ap_mask = y != 0
    ap_base = _make_ap_base()
    p_art_oof = cross_val_predict(ap_base, e_norm[ap_mask], (y[ap_mask] == 1).astype(int), cv=5, method='predict_proba')[:, 1]
    ap_clf = _make_ap_base().fit(e_norm[ap_mask], (y[ap_mask] == 1).astype(int))
    p_art = ap_clf.predict_proba(e_norm)[:, 1]
    p_art[ap_mask] = p_art_oof

    y_ai = (y == 0).astype(int)
    p_ai = cross_val_predict(_make_ai_base(), f_aug, y_ai, cv=5, method='predict_proba')[:, 1]
    ai_clf = _make_ai_base().fit(f_aug, y_ai)

    pho_dom = (y == 2) | ((y == 0) & (p_art < 0.65))
    p_pho_dom = cross_val_predict(_make_pho_base(), f_pho[pho_dom], (y[pho_dom] == 0).astype(int), cv=5, method='predict_proba')[:, 1]
    ai_pho = _make_pho_base().fit(f_pho[pho_dom], (y[pho_dom] == 0).astype(int))
    p_ai_pho = ai_pho.predict_proba(f_pho)[:, 1]
    p_ai_pho[pho_dom] = p_pho_dom

    pca = Pipeline([('sc', StandardScaler()), ('pca', PCA(n_components=6, random_state=42))]).fit(e_norm)
    x_meta = np.hstack([f_aug, p_art[:, None], p_ai[:, None], p_ai_pho[:, None], pca.transform(e_norm)])
    meta = _make_meta().fit(x_meta, y)

    return {
        'ap_clf': ap_clf,
        'ai_clf': ai_clf,
        'ai_pho': ai_pho,
        'pca': pca,
        'meta': meta,
        'classes': CLASSES,
        'feature_names': FEATURE_NAMES,
    }


def predict_bundle_batch(bundle: dict, F_raw: np.ndarray, E: np.ndarray) -> np.ndarray:
    f_aug, f_pho = build_classifier_features(F_raw)
    e_norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-6)
    p_art = bundle['ap_clf'].predict_proba(e_norm)[:, 1:2]
    p_ai = bundle['ai_clf'].predict_proba(f_aug)[:, 1:2]
    p_ai_pho = bundle['ai_pho'].predict_proba(f_pho)[:, 1:2]
    x_meta = np.hstack([f_aug, p_art, p_ai, p_ai_pho, bundle['pca'].transform(e_norm)])
    return bundle['meta'].predict_proba(x_meta)


def gather_training_samples(extra_calib_dir: str | None = None):
    ai_files = (
        sorted(glob.glob(os.path.join(BASE_DIR, 'test_dataset', 'fake', '*')))
        + [
            os.path.join(BASE_DIR, 'uploads', 'Absolute_Reality_v16_A_portrait_.jpg'),
            os.path.join(BASE_DIR, 'uploads', 'Absolute_Reality_v16_A_portrait_of_Nzynga_the_ruler_of_Angola_2.jpg'),
            os.path.join(BASE_DIR, 'uploads', 'Default_A_portrait_of_Nzynga_which_is_female_the_ruler_of_Ango_2.jpg'),
            os.path.join(BASE_DIR, 'uploads', 'Default_king_in_the_place_1.jpg'),
            os.path.join(BASE_DIR, 'uploads', 'FjLZiZ_acAIq-lf.jpg'),
            os.path.join(BASE_DIR, 'uploads', 'uhnunbi8_elon-musk-as-groom_625x300_31_May_23.jpg'),
            os.path.join(BASE_DIR, 'uploads', 'ts9dtkq8_selfies-from-the-past_625x300_21_March_23.jpg'),
            os.path.join(BASE_DIR, 'static', 'uploads', '27fce38baf1e469894bd83621b4c63a1_Mirror_Selfie_in_a_Cozy_Dressing_Room.png'),
            os.path.join(BASE_DIR, 'static', 'uploads', '37e64b8f562b4f7ea26db1bba23d8468_Sunlit_Textured_Shirt_Selfie.png'),
            os.path.join(BASE_DIR, 'static', 'uploads', '8a2d09fc0c764a5ab8f6ee16c87fffbe_download_90.jpeg'),
        ]
    )
    real_art_files = sorted(glob.glob(os.path.join(BASE_DIR, 'test_dataset', 'real', '*')))
    real_photo_files = (
        sorted(glob.glob(os.path.join(BASE_DIR, 'uploads', 'Au_*')))
        + sorted(glob.glob(os.path.join(BASE_DIR, 'uploads', 'pexels-*')))
        + sorted(glob.glob(os.path.join(BASE_DIR, 'uploads', 'WhatsApp Image*')))
        + [
            os.path.join(BASE_DIR, 'uploads', 'Ethiopia-UN0418425.jpg'),
            os.path.join(BASE_DIR, 'uploads', 'theju_photo.jpeg'),
            os.path.join(BASE_DIR, 'uploads', 'lion.jpg'),
            os.path.join(BASE_DIR, 'uploads', '001_O.png'),
            os.path.join(BASE_DIR, 'uploads', '002_O.png'),
            os.path.join(BASE_DIR, 'uploads', '010_O.png'),
            os.path.join(BASE_DIR, 'uploads', '011_O.png'),
            os.path.join(BASE_DIR, 'uploads', '029_O.png'),
            os.path.join(BASE_DIR, 'uploads', '2. pexels-_0.jpeg'),
            os.path.join(BASE_DIR, 'uploads', 'robots-assembly-line-adobestock-101709371.jpeg'),
            os.path.join(BASE_DIR, 'static', 'uploads', '8e9dfab5d9d44349903f54e889ab125b_IMG_20261129_135914.jpg'),
            os.path.join(BASE_DIR, 'static', 'uploads', 'd5d176446c5c46c28e72540332fe91a4_4a11b90c85e2eaa6567ab249a2fe3b58.png'),
            os.path.join(BASE_DIR, 'static', 'uploads', '2ef65339ea0049209af2f5d5f0f2c63b_OIP.png'),
            os.path.join(BASE_DIR, 'static', 'uploads', '28b8f09ae75b4a61876a6f3d4d2c21ac_download_93.jpeg'),
        ]
    )
    if extra_calib_dir and os.path.isdir(extra_calib_dir):
        ai_files += [p for p in sorted(glob.glob(os.path.join(extra_calib_dir, 'ai_generated', '*'))) if 'hemg_' not in os.path.basename(p)]
        real_art_files += sorted(glob.glob(os.path.join(extra_calib_dir, 'real_art', '*')))
        real_photo_files += sorted(glob.glob(os.path.join(extra_calib_dir, 'real_photo', '*')))

    return [(0, ai_files), (1, real_art_files), (2, real_photo_files)]


def plot_dark_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, output_path: str):
    glass_cmap = LinearSegmentedColormap.from_list(
        'detectify_glass',
        ['#0f172a', '#164e63', '#0284c7', '#38bdf8', '#34d399'],
    )
    fig, ax = plt.subplots(figsize=(6.6, 5.4), facecolor=THEME_BG)
    ax.set_facecolor(THEME_PANEL)

    im = ax.imshow(cm, interpolation='nearest', cmap=glass_cmap)
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color=THEME_MUTED)
    plt.setp(cbar.ax.get_yticklabels(), color=THEME_MUTED)
    cbar.outline.set_edgecolor(THEME_BORDER)

    ticks = np.arange(len(class_names))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(class_names, fontsize=10, fontweight='bold', color=THEME_TEXT)
    ax.set_yticklabels(class_names, fontsize=10, fontweight='bold', color=THEME_TEXT)
    ax.set_xlabel('Predicted Class', fontsize=11, labelpad=10, color=THEME_MUTED)
    ax.set_ylabel('True Class', fontsize=11, labelpad=10, color=THEME_MUTED)
    ax.set_title(title, fontsize=13, fontweight='bold', pad=14, color=THEME_TEXT)

    thresh = cm.max() * 0.55 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, f'{int(cm[i, j])}',
                ha='center', va='center',
                fontsize=15, fontweight='bold',
                color='#031120' if cm[i, j] > thresh else THEME_TEXT,
            )

    for spine in ax.spines.values():
        spine.set_edgecolor(THEME_BORDER)

    fig.tight_layout(pad=1.6)
    fig.savefig(output_path, dpi=160, facecolor=THEME_BG, bbox_inches='tight')
    plt.close(fig)


def plot_dark_comparison(artbench_acc: float, hybrid_acc: float, output_path: str):
    labels = ['Baseline CNN', 'Hybrid 3-Class\n(DINOv2+ViT+FFT)', 'ArtBench ELA\n+ CNN', 'IEEE Access\n2025 Paper']
    values = [0.92, hybrid_acc, artbench_acc, 0.99]
    colors = [AMBER, VIOLET, CYAN, EMERALD]

    fig, ax = plt.subplots(figsize=(8.2, 4.6), facecolor=THEME_BG)
    ax.set_facecolor(THEME_PANEL)
    bars = ax.bar(labels, values, color=colors, width=0.52, edgecolor='#ffffff22', linewidth=1)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel('Accuracy', color=THEME_MUTED)
    ax.set_title('Architecture Benchmark Comparison', fontsize=13, fontweight='bold', pad=12)
    ax.grid(axis='y', color='#1e293b', linestyle='--', linewidth=0.8)

    for spine in ax.spines.values():
        spine.set_edgecolor(THEME_BORDER)

    for bar, val in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.02,
            f'{val * 100:.1f}%',
            ha='center',
            fontsize=10.5,
            fontweight='bold',
            color=THEME_TEXT,
        )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, facecolor=THEME_BG)
    plt.close(fig)


def plot_feature_importance(bundle: dict, output_path: str):
    all_names = FEATURE_NAMES + [
        'Art vs Photo Style Head',
        'Forensic AI vs Auth Head',
        'Photo-Domain AI Head',
    ] + [f'MobileNetV3 PC{i + 1}' for i in range(6)]
    importances = bundle['meta'].named_estimators_['et'].feature_importances_
    top_idx = np.argsort(importances)[-12:]

    fig, ax = plt.subplots(figsize=(8.4, 5.2), facecolor=THEME_BG)
    ax.set_facecolor(THEME_PANEL)
    y_pos = np.arange(len(top_idx))
    ax.barh(y_pos, importances[top_idx], color=CYAN, alpha=0.88, edgecolor='#7dd3fc44')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([all_names[i] for i in top_idx], fontsize=9.5, color=THEME_TEXT)
    ax.set_xlabel('Relative Ensemble Importance', color=THEME_MUTED)
    ax.set_title('Top Multimodal Signals (DINOv2 + ViT + FFT + Sensor + MNV3)', fontsize=11.5, fontweight='bold', pad=12)
    ax.grid(axis='x', color='#1e293b', linestyle='--', linewidth=0.8)

    for spine in ax.spines.values():
        spine.set_edgecolor(THEME_BORDER)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, facecolor=THEME_BG)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='Train Detectify 3-class multimodal forensic ensemble.')
    parser.add_argument('--cache-npz', type=str, default=None, help='Optional cached .npz feature archive (F, E, y, paths).')
    parser.add_argument('--calib-dir', type=str, default=None, help='Optional calibration image folder with ai_generated, real_art, real_photo.')
    args = parser.parse_args()

    os.makedirs(STATIC_DIR, exist_ok=True)
    if args.cache_npz and os.path.exists(args.cache_npz):
        cached = np.load(args.cache_npz, allow_pickle=True)
        F0, E0, y0, p0 = cached['F'], cached['E'], cached['y'], cached['paths']
        mask = np.array(['hemg_' not in os.path.basename(str(p)) and 'sc_listen' not in os.path.basename(str(p)) for p in p0])
        F = np.asarray(F0[mask], dtype=np.float32)
        E = np.asarray(E0[mask], dtype=np.float32)
        y = np.asarray(y0[mask], dtype=np.int32)
    else:
        cnn_model = LiteCNNModel(TFLITE_PATH)
        mnv3_model = MobileNetEmbedder(MNV3_PATH)
        vit_model = ViTDetector(VIT_ONNX_PATH)
        guard_model = ForensicsGuardDetector(GUARD_ONNX_PATH) if os.path.exists(GUARD_ONNX_PATH) else None

        fors, embs, ys = [], [], []
        for label, files in gather_training_samples(args.calib_dir):
            for path in files:
                if not os.path.exists(path):
                    continue
                f_vec, emb, _, _, _ = extract_forensic_features(path, cnn_model, vit_model, mnv3_model, guard_model)
                fors.append(f_vec)
                embs.append(emb)
                ys.append(label)
        F = np.array(fors, dtype=np.float32)
        E = np.array(embs, dtype=np.float32)
        y = np.array(ys, dtype=np.int32)

    print(f'Loaded {len(y)} multi-domain samples:', {CLASSES[i]: int(np.sum(y == i)) for i in range(3)})

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(y), 3), dtype=np.float32)
    for tr, va in skf.split(F, y):
        fold_bundle = fit_stacked_ensemble(F[tr], E[tr], y[tr])
        oof_probs[va] = predict_bundle_batch(fold_bundle, F[va], E[va])

    oof_preds = np.argmax(oof_probs, axis=1)
    cv_acc = float(accuracy_score(y, oof_preds))
    cm_hybrid = confusion_matrix(y, oof_preds)
    report = classification_report(y, oof_preds, target_names=CLASSES, output_dict=True)
    print(f'5-Fold Stratified CV Accuracy (n={len(y)}): {cv_acc:.4f}')
    print(classification_report(y, oof_preds, target_names=CLASSES))

    final_bundle = fit_stacked_ensemble(F, E, y)
    joblib.dump(final_bundle, HYBRID_MODEL_PATH)
    print(f'Saved multimodal hybrid model -> {HYBRID_MODEL_PATH}')

    with open(METRICS_PATH, 'r', encoding='utf-8') as fp:
        metrics = json.load(fp)

    metrics['hybrid'] = {
        'accuracy': cv_acc,
        'precision': float(report['weighted avg']['precision']),
        'recall': float(report['weighted avg']['recall']),
        'f1_score': float(report['weighted avg']['f1-score']),
        'classes': CLASSES,
        'confusion_matrix': cm_hybrid.tolist(),
        'sample_count': int(len(y)),
    }
    with open(METRICS_PATH, 'w', encoding='utf-8') as fp:
        json.dump(metrics, fp, indent=2)

    plot_dark_confusion_matrix(
        cm_hybrid,
        ['AI Generated', 'Real Art', 'Real Shot'],
        f'Multi-Domain 5-Fold CV Confusion Matrix (n={len(y)})',
        os.path.join(STATIC_DIR, 'domain_confusion_matrix.png'),
    )
    plot_dark_comparison(float(metrics['accuracy']), cv_acc, os.path.join(STATIC_DIR, 'comparison.png'))
    plot_feature_importance(final_bundle, os.path.join(STATIC_DIR, 'feature_importance.png'))
    print('Updated metrics.json and regenerated dark-themed charts!')


if __name__ == '__main__':
    main()
