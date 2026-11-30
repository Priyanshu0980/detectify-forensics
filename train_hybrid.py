import glob
import json
import os
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import LeaveOneOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tensorflow import keras

from forensic_engine import CLASSES, FEATURE_NAMES, extract_forensic_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'model_ai_artbench_run.h5')
HYBRID_MODEL_PATH = os.path.join(BASE_DIR, 'model_hybrid_forensic.joblib')
METRICS_PATH = os.path.join(BASE_DIR, 'metrics.json')
STATIC_DIR = os.path.join(BASE_DIR, 'static')

# Dark glassmorphism matplotlib palette matching Detectify UI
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
            ('et', ExtraTreesClassifier(n_estimators=400, random_state=42, class_weight='balanced')),
            ('rf', RandomForestClassifier(n_estimators=300, random_state=42, class_weight='balanced')),
            ('gb', GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=42)),
            ('mlp', Pipeline([
                ('sc', StandardScaler()),
                ('mlp', MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42)),
            ])),
        ],
        voting='soft',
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


def plot_dark_training_curves(metrics: dict, output_path: str):
    epochs = range(1, len(metrics['train_accuracy']) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), facecolor=THEME_BG)

    for ax in axes:
        ax.set_facecolor(THEME_PANEL)
        ax.grid(color='#1e293b', linestyle='--', linewidth=0.8)
        for spine in ax.spines.values():
            spine.set_edgecolor(THEME_BORDER)

    axes[0].plot(epochs, metrics['train_accuracy'], color=CYAN, marker='o', linewidth=2.2, markersize=4, label='Train Accuracy')
    axes[0].plot(epochs, metrics['val_accuracy'], color=EMERALD, marker='o', linewidth=2.2, markersize=4, label='Validation Accuracy')
    axes[0].set_title('Model Accuracy Across Epochs', fontsize=12, fontweight='bold', pad=10)
    axes[0].set_xlabel('Epoch', color=THEME_MUTED)
    axes[0].set_ylabel('Accuracy', color=THEME_MUTED)
    axes[0].legend(facecolor=THEME_BG, edgecolor=THEME_BORDER, labelcolor=THEME_TEXT)

    axes[1].plot(epochs, metrics['train_loss'], color=VIOLET, marker='o', linewidth=2.2, markersize=4, label='Train Loss')
    axes[1].plot(epochs, metrics['val_loss'], color=ROSE, marker='o', linewidth=2.2, markersize=4, label='Validation Loss')
    axes[1].set_title('Cross-Entropy Loss Across Epochs', fontsize=12, fontweight='bold', pad=10)
    axes[1].set_xlabel('Epoch', color=THEME_MUTED)
    axes[1].set_ylabel('Loss', color=THEME_MUTED)
    axes[1].legend(facecolor=THEME_BG, edgecolor=THEME_BORDER, labelcolor=THEME_TEXT)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, facecolor=THEME_BG)
    plt.close(fig)


def plot_dark_comparison(artbench_acc: float, hybrid_acc: float, output_path: str):
    labels = ['Baseline CNN', 'Hybrid 3-Class\n(Photos + Art)', 'ArtBench ELA\n+ CNN', 'IEEE Access\n2025 Paper']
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
    et_imp = clf.named_estimators_['et'].feature_importances_
    rf_imp = clf.named_estimators_['rf'].feature_importances_
    importances = 0.5 * (et_imp + rf_imp)
    top_idx = np.argsort(importances)[-12:]

    fig, ax = plt.subplots(figsize=(8.2, 5.2), facecolor=THEME_BG)
    ax.set_facecolor(THEME_PANEL)
    y_pos = np.arange(len(top_idx))
    ax.barh(y_pos, importances[top_idx], color=CYAN, alpha=0.88, edgecolor='#7dd3fc44')
    ax.set_yticks(y_pos)
    ax.set_yticklabels([FEATURE_NAMES[i] for i in top_idx], fontsize=9.5, color=THEME_TEXT)
    ax.set_xlabel('Relative Ensemble Importance', color=THEME_MUTED)
    ax.set_title('Top Forensic Signals Driving Real Photo & AI Art Detection', fontsize=12, fontweight='bold', pad=12)
    ax.grid(axis='x', color='#1e293b', linestyle='--', linewidth=0.8)

    for spine in ax.spines.values():
        spine.set_edgecolor(THEME_BORDER)

    fig.tight_layout()
    fig.savefig(output_path, dpi=160, facecolor=THEME_BG)
    plt.close(fig)


def main():
    os.makedirs(STATIC_DIR, exist_ok=True)
    cnn_model = keras.models.load_model(MODEL_PATH)

    X_list, y_list = [], []
    for label, files in gather_training_samples():
        for path in files:
            if not os.path.exists(path):
                continue
            feats, _, _, _ = extract_forensic_features(path, cnn_model)
            X_list.append(feats)
            y_list.append(label)

    X = np.array(X_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    print(f'Loaded {len(X)} multi-domain samples:', {CLASSES[i]: int(np.sum(y == i)) for i in range(3)})

    # Leave-One-Out CV for unbiased multi-domain evaluation
    loo = LeaveOneOut()
    oof_preds = np.zeros_like(y)
    for tr, va in loo.split(X, y):
        fold_clf = build_classifier()
        fold_clf.fit(X[tr], y[tr])
        oof_preds[va] = fold_clf.predict(X[va])

    loo_acc = float(accuracy_score(y, oof_preds))
    cm_hybrid = confusion_matrix(y, oof_preds)
    report = classification_report(y, oof_preds, target_names=CLASSES, output_dict=True)
    print(f'Hybrid LOO Accuracy: {loo_acc:.4f}')
    print(classification_report(y, oof_preds, target_names=CLASSES))

    # Fit final hybrid model on all samples
    final_clf = build_classifier()
    final_clf.fit(X, y)
    joblib.dump(
        {
            'classifier': final_clf,
            'classes': CLASSES,
            'feature_names': FEATURE_NAMES,
        },
        HYBRID_MODEL_PATH,
    )
    print(f'Saved hybrid forensic model -> {HYBRID_MODEL_PATH}')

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

    # Regenerate all dashboard images in dark glassmorphism theme
    cm_artbench = np.array(metrics['confusion_matrix'], dtype=np.int32)
    plot_dark_confusion_matrix(
        cm_artbench,
        ['AI Generated', 'Real Human Art'],
        'AI-ArtBench Validation Confusion Matrix (n=950)',
        os.path.join(STATIC_DIR, 'confusion_matrix.png'),
    )
    plot_dark_confusion_matrix(
        cm_hybrid,
        ['AI Art', 'Human Art', 'Real Photo'],
        f'Multi-Domain LOO Confusion Matrix (n={len(y)})',
        os.path.join(STATIC_DIR, 'domain_confusion_matrix.png'),
    )
    plot_dark_training_curves(metrics, os.path.join(STATIC_DIR, 'training_curve.png'))
    plot_dark_comparison(float(metrics['accuracy']), loo_acc, os.path.join(STATIC_DIR, 'comparison.png'))
    plot_feature_importance(final_clf, os.path.join(STATIC_DIR, 'feature_importance.png'))
    print('All dark-themed performance visualizations generated successfully!')


if __name__ == '__main__':
    main()
