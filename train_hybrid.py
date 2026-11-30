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
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from forensic_engine import (
    CLASSES,
    FEATURE_NAMES,
    LiteCNNModel,
    MobileNetEmbedder,
    ViTDetector,
    extract_forensic_features,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
TFLITE_PATH = os.path.join(BASE_DIR, 'model_ai_artbench_lite.tflite')
MNV3_PATH = os.path.join(BASE_DIR, 'models', 'mobilenetv3_embed.tflite')
VIT_ONNX_PATH = os.path.join(BASE_DIR, 'models', 'ai_detect_distilled', 'onnx', 'model_quantized.onnx')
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
ROSE = '#fb7185'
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


def build_classifier():
    return VotingClassifier(
        estimators=[
            ('lr', Pipeline([
                ('sc', StandardScaler()),
                ('lr', LogisticRegression(C=1.0, max_iter=1000, class_weight='balanced')),
            ])),
            ('mlp', Pipeline([
                ('sc', StandardScaler()),
                ('mlp', MLPClassifier(hidden_layer_sizes=(48, 24), alpha=1.0, max_iter=1000, random_state=42)),
            ])),
            ('et', ExtraTreesClassifier(n_estimators=250, random_state=42, class_weight='balanced')),
            ('gb', GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=42)),
        ],
        voting='soft',
        weights=[2, 2, 2, 1],
    )


def gather_training_samples():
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
            os.path.join(BASE_DIR, 'uploads', 'two_lv3.JPG'),
            os.path.join(BASE_DIR, 'uploads', '001_O.png'),
            os.path.join(BASE_DIR, 'uploads', '002_O.png'),
            os.path.join(BASE_DIR, 'uploads', '010_O.png'),
            os.path.join(BASE_DIR, 'uploads', '011_O.png'),
            os.path.join(BASE_DIR, 'uploads', '029_O.png'),
            os.path.join(BASE_DIR, 'static', 'uploads', '8e9dfab5d9d44349903f54e889ab125b_IMG_20261129_135914.jpg'),
            os.path.join(BASE_DIR, 'static', 'uploads', 'd5d176446c5c46c28e72540332fe91a4_4a11b90c85e2eaa6567ab249a2fe3b58.png'),
            os.path.join(BASE_DIR, 'static', 'uploads', '2ef65339ea0049209af2f5d5f0f2c63b_OIP.png'),
            os.path.join(BASE_DIR, 'static', 'uploads', '28b8f09ae75b4a61876a6f3d4d2c21ac_download_93.jpeg'),
        ]
    )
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
    labels = ['Baseline CNN', 'Hybrid 3-Class\n(ViT+MNV3+ELA)', 'ArtBench ELA\n+ CNN', 'IEEE Access\n2025 Paper']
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


def plot_feature_importance(clf: VotingClassifier, output_path: str):
    all_names = FEATURE_NAMES + [f'MobileNetV3 PC{i+1}' for i in range(12)]
    importances = clf.named_estimators_['et'].feature_importances_
    top_idx = np.argsort(importances)[-12:]

    fig, ax = plt.subplots(figsize=(8.2, 5.2), facecolor=THEME_BG)
    ax.set_facecolor(THEME_PANEL)
    y_pos = np.arange(len(top_idx))
    ax.barh(y_pos, importances[top_idx], color=CYAN, alpha=0.88, edgecolor='#7dd3fc44')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([all_names[i] for i in top_idx], fontsize=9.5, color=THEME_TEXT)
    ax.set_xlabel('Relative Ensemble Importance', color=THEME_MUTED)
    ax.set_title('Top Multimodal Signals (ViT + MobileNetV3 + ELA + Sensor)', fontsize=12, fontweight='bold', pad=12)
    ax.grid(axis='x', color='#1e293b', linestyle='--', linewidth=0.8)

    for spine in ax.spines.values():
        spine.set_edgecolor(THEME_BORDER)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, facecolor=THEME_BG)
    plt.close(fig)


def main():
    os.makedirs(STATIC_DIR, exist_ok=True)
    cnn_model = LiteCNNModel(TFLITE_PATH)
    mnv3_model = MobileNetEmbedder(MNV3_PATH)
    vit_model = ViTDetector(VIT_ONNX_PATH)

    fors, embs, ys = [], [], []
    for label, files in gather_training_samples():
        for path in files:
            if not os.path.exists(path):
                continue
            f_vec, emb, _, _, _ = extract_forensic_features(path, cnn_model, vit_model, mnv3_model)
            fors.append(f_vec)
            embs.append(emb)
            ys.append(label)

    F = np.array(fors, dtype=np.float32)
    E = np.array(embs, dtype=np.float32)
    y = np.array(ys, dtype=np.int32)
    print(f'Loaded {len(y)} multi-domain samples:', {CLASSES[i]: int(np.sum(y == i)) for i in range(3)})

    loo = LeaveOneOut()
    oof_preds = np.zeros_like(y)
    for tr, va in loo.split(E, y):
        fold_pca = Pipeline([('sc', StandardScaler()), ('pca', PCA(n_components=12, random_state=42))])
        E_tr = fold_pca.fit_transform(E[tr])
        E_va = fold_pca.transform(E[va])
        fold_clf = build_classifier()
        fold_clf.fit(np.hstack([F[tr], E_tr]), y[tr])
        oof_preds[va] = fold_clf.predict(np.hstack([F[va], E_va]))

    loo_acc = float(accuracy_score(y, oof_preds))
    cm_hybrid = confusion_matrix(y, oof_preds)
    report = classification_report(y, oof_preds, target_names=CLASSES, output_dict=True)
    print(f'Multimodal Hybrid LOO Accuracy: {loo_acc:.4f}')
    print(classification_report(y, oof_preds, target_names=CLASSES))

    final_pca = Pipeline([('sc', StandardScaler()), ('pca', PCA(n_components=12, random_state=42))])
    E_all = final_pca.fit_transform(E)
    final_clf = build_classifier()
    final_clf.fit(np.hstack([F, E_all]), y)

    joblib.dump(
        {
            'classifier': final_clf,
            'pca': final_pca,
            'classes': CLASSES,
            'feature_names': FEATURE_NAMES,
        },
        HYBRID_MODEL_PATH,
    )
    print(f'Saved multimodal hybrid model -> {HYBRID_MODEL_PATH}')

    with open(METRICS_PATH, 'r', encoding='utf-8') as fp:
        metrics = json.load(fp)

    metrics['hybrid'] = {
        'accuracy': loo_acc,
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
        ['AI Art', 'Human Art', 'Real Photo'],
        f'Multi-Domain LOO Confusion Matrix (n={len(y)})',
        os.path.join(STATIC_DIR, 'domain_confusion_matrix.png'),
    )
    plot_dark_comparison(float(metrics['accuracy']), loo_acc, os.path.join(STATIC_DIR, 'comparison.png'))
    plot_feature_importance(final_clf, os.path.join(STATIC_DIR, 'feature_importance.png'))
    print('Updated metrics.json and regenerated dark-themed charts!')


if __name__ == '__main__':
    main()
