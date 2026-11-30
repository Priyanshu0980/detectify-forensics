import gc
import io
import json
import os
import uuid

import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request, send_from_directory, url_for
from PIL import Image, ImageChops, ImageEnhance, UnidentifiedImageError
from werkzeug.exceptions import RequestEntityTooLarge
from werkzeug.utils import secure_filename

from forensic_engine import (
    ForensicsGuardDetector,
    LiteCNNModel,
    MobileNetEmbedder,
    ViTDetector,
    extract_forensic_features,
    predict_hybrid_bundle,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, 'static')
UPLOADS_DIR = os.path.join(STATIC_DIR, 'uploads')
ELA_DIR = os.path.join(STATIC_DIR, 'ela_images')
PIPELINE_DIR = os.path.join(STATIC_DIR, 'pipeline')
TEST_DATASET_DIR = os.path.join(BASE_DIR, 'test_dataset')

TFLITE_FILENAME = 'model_ai_artbench_lite.tflite'
TFLITE_PATH = os.path.join(BASE_DIR, TFLITE_FILENAME)
MNV3_PATH = os.path.join(BASE_DIR, 'models', 'mobilenetv3_embed.tflite')
VIT_ONNX_PATH = os.path.join(BASE_DIR, 'models', 'ai_detect_distilled', 'onnx', 'model_quantized.onnx')
GUARD_ONNX_PATH = os.path.join(BASE_DIR, 'models', 'forensics_guard_tiny', 'model.onnx')
MODEL_FILENAME = 'model_ai_artbench_run.h5'
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILENAME)
HYBRID_MODEL_PATH = os.path.join(BASE_DIR, 'model_hybrid_forensic.joblib')
METRICS_PATH = os.path.join(BASE_DIR, 'metrics.json')
COMPARISON_PATH = os.path.join(STATIC_DIR, 'comparison.png')

ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp', '.tif', '.tiff'}
MAX_UPLOAD_BYTES = 16 * 1024 * 1024  # 16 MB

for folder in (STATIC_DIR, UPLOADS_DIR, ELA_DIR, PIPELINE_DIR):
    os.makedirs(folder, exist_ok=True)

app = Flask(
    __name__,
    static_folder=STATIC_DIR,
    template_folder=os.path.join(BASE_DIR, 'templates'),
)
app.config['MAX_CONTENT_LENGTH'] = MAX_UPLOAD_BYTES

print('=' * 60)
if os.path.exists(TFLITE_PATH):
    print('MODEL PATH (TFLite):', TFLITE_PATH)
    model = LiteCNNModel(TFLITE_PATH)
    feature_model = None
else:
    from tensorflow import keras
    print('MODEL PATH (Keras H5):', MODEL_PATH)
    model = keras.models.load_model(MODEL_PATH)
    feature_model = keras.Model(
        inputs=model.inputs,
        outputs=model.get_layer('conv2d').output,
    )
mnv3_model = MobileNetEmbedder(MNV3_PATH) if os.path.exists(MNV3_PATH) else None
vit_model = ViTDetector(VIT_ONNX_PATH) if os.path.exists(VIT_ONNX_PATH) else None
guard_model = ForensicsGuardDetector(GUARD_ONNX_PATH) if os.path.exists(GUARD_ONNX_PATH) else None
hybrid_bundle = joblib.load(HYBRID_MODEL_PATH) if os.path.exists(HYBRID_MODEL_PATH) else None
gc.collect()
print(
    'Models loaded! TFLite:', isinstance(model, LiteCNNModel),
    '| Guard:', guard_model is not None,
    '| ViT:', vit_model is not None,
    '| MNV3:', mnv3_model is not None,
    '| Hybrid:', hybrid_bundle is not None,
)
print('=' * 60)


def load_metrics():
    if not os.path.exists(METRICS_PATH):
        return None
    with open(METRICS_PATH, 'r', encoding='utf-8') as fp:
        return json.load(fp)


def ensure_comparison_chart(my_model_accuracy: float, hybrid_accuracy: float | None = None):
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib.figure import Figure
    if hybrid_accuracy is not None:
        labels = ['Baseline CNN', 'Hybrid 3-Class\n(DINOv2+ViT+FFT)', 'ArtBench ELA\n+ CNN', 'IEEE Access\n2025 Paper']
        values = [0.92, hybrid_accuracy, my_model_accuracy, 0.99]
        colors = ['#fbbf24', '#a78bfa', '#38bdf8', '#34d399']
    else:
        labels = ['Baseline CNN', 'ArtBench ELA\n+ CNN', 'IEEE Access\n2025 Paper']
        values = [0.92, my_model_accuracy, 0.99]
        colors = ['#fbbf24', '#38bdf8', '#34d399']

    fig = Figure(figsize=(8.2, 4.6), facecolor='#090f1e')
    ax = fig.add_subplot(111)
    ax.set_facecolor('#0f172a')
    bars = ax.bar(labels, values, color=colors, width=0.52, edgecolor='#ffffff22', linewidth=1)
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel('Accuracy', color='#94a3b8')
    ax.set_title('Architecture Benchmark Comparison', color='#f8fafc', fontweight='bold', pad=12)
    ax.grid(axis='y', color='#1e293b', linestyle='--', linewidth=0.8)
    ax.tick_params(colors='#94a3b8')
    for spine in ax.spines.values():
        spine.set_edgecolor('#334155')

    for bar, value in zip(bars, values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.02,
            f'{value * 100:.1f}%',
            ha='center',
            color='#f8fafc',
            fontweight='bold',
        )

    fig.tight_layout()
    fig.savefig(COMPARISON_PATH, dpi=160, facecolor='#090f1e')


def static_filename(path: str) -> str:
    abs_path = os.path.abspath(path)
    try:
        rel_path = os.path.relpath(abs_path, STATIC_DIR)
        if not rel_path.startswith('..'):
            return rel_path.replace('\\', '/')
    except ValueError:
        pass
    normalized_path = path.replace('\\', '/').lstrip('/')
    return normalized_path[7:] if normalized_path.startswith('static/') else normalized_path


def convert_to_ela_image(image_path: str, quality: int = 90) -> Image.Image:
    with Image.open(image_path) as opened:
        image = opened.convert('RGB')

    buffer = io.BytesIO()
    image.save(buffer, 'JPEG', quality=quality)
    buffer.seek(0)

    with Image.open(buffer) as temp_image:
        ela_image = ImageChops.difference(image, temp_image)

    extrema = ela_image.getextrema()
    max_diff = max(ex[1] for ex in extrema)
    scale = 255.0 / max_diff if max_diff != 0 else 1.0
    return ImageEnhance.Brightness(ela_image).enhance(scale)


def prepare_image(image_path: str) -> np.ndarray:
    image_size = (128, 128)
    with Image.open(image_path) as opened:
        ela_image = opened.convert('RGB').resize(image_size)
    return np.array(ela_image, dtype=np.float32) / 255.0


def convert_and_save_ela_image(image_path: str, upload_id: str) -> str:
    ela_image = convert_to_ela_image(image_path)
    ela_path = os.path.join(ELA_DIR, f'ela_{upload_id}.png')
    ela_image.save(ela_path)
    return ela_path


def predict_with_probabilities(ela_image_path: str):
    image_array = prepare_image(ela_image_path)
    batch = image_array.reshape(1, 128, 128, 3)
    prediction = model.predict(batch, verbose=0)[0]

    ai_prob = round(float(prediction[0]) * 100, 2)
    real_prob = round(float(prediction[1]) * 100, 2)
    predicted_index = int(np.argmax(prediction))
    confidence = round(float(prediction[predicted_index]) * 100, 2)
    result = 'AI Generated' if predicted_index == 0 else 'Real Art'

    return confidence, result, image_array, ai_prob, real_prob


def predict_fake_real(ela_image_path: str):
    confidence, result, image_array, _, _ = predict_with_probabilities(ela_image_path)
    return confidence, result, image_array


def save_feature_map(image_array: np.ndarray, upload_id: str) -> str:
    if isinstance(model, LiteCNNModel):
        feature_maps = model.extract_conv2d(image_array)
    else:
        feature_maps = feature_model.predict(image_array.reshape(1, 128, 128, 3), verbose=0)[0]
    feature_count = min(feature_maps.shape[-1], 16)
    tile_size = feature_maps.shape[0]
    montage = Image.new('RGB', (tile_size * 4, tile_size * 4))

    for index in range(feature_count):
        feature_map = feature_maps[:, :, index]
        minimum = float(feature_map.min())
        maximum = float(feature_map.max())
        if maximum > minimum:
            normalized = (feature_map - minimum) / (maximum - minimum)
        else:
            normalized = np.zeros_like(feature_map, dtype=np.float32)
        feature_image = Image.fromarray((normalized * 255).clip(0, 255).astype(np.uint8), mode='L').convert('RGB')
        montage.paste(feature_image, ((index % 4) * tile_size, (index // 4) * tile_size))

    feature_path = os.path.join(PIPELINE_DIR, f'features_{upload_id}.png')
    montage.save(feature_path)
    return feature_path


def build_pipeline_steps(original_path, ela_path, normalized_array, upload_id, confidence, result):
    os.makedirs(PIPELINE_DIR, exist_ok=True)
    with Image.open(ela_path) as opened:
        ela_image = opened.convert('RGB')

    resized_path = os.path.join(PIPELINE_DIR, f'resized_{upload_id}.png')
    normalized_path = os.path.join(PIPELINE_DIR, f'normalized_{upload_id}.png')

    resized_image = ela_image.resize((128, 128), Image.Resampling.LANCZOS)
    resized_image.save(resized_path)
    Image.fromarray((normalized_array * 255).clip(0, 255).astype(np.uint8)).save(normalized_path)

    feature_path = save_feature_map(normalized_array, upload_id)
    original_url = url_for('static', filename=static_filename(original_path))
    ela_url = url_for('static', filename=static_filename(ela_path))
    resized_url = url_for('static', filename=static_filename(resized_path))
    normalized_url = url_for('static', filename=static_filename(normalized_path))
    feature_url = url_for('static', filename=static_filename(feature_path))

    return [
        {
            'step': '01',
            'name': 'Original Image',
            'description': 'Raw artwork or photograph decoded into RGB color space.',
            'image': original_url,
        },
        {
            'step': '02',
            'name': 'Error Level Analysis (ELA)',
            'description': 'Recompressed at 90% JPEG quality to expose compression residuals.',
            'image': ela_url,
        },
        {
            'step': '03',
            'name': 'Image Preprocessing',
            'description': 'ELA map resized to 128x128 spatial tensor + multi-crop 256px patches.',
            'image': resized_url,
        },
        {
            'step': '04',
            'name': 'Normalization & SRM Noise',
            'description': 'Tensor scaled to [0, 1] alongside chroma subsampling & Bayer residual checks.',
            'image': normalized_url,
        },
        {
            'step': '05',
            'name': 'CNN Feature Extraction',
            'description': 'First Conv2D block activation montage across 16 learned filters.',
            'image': feature_url,
        },
        {
            'step': '06',
            'name': 'Hybrid Classification',
            'description': 'Fuses 4-block CNN predictions with native camera noise & FFT spectrum.',
            'image': original_url,
            'value': result,
        },
        {
            'step': '07',
            'name': 'Confidence Score',
            'description': 'Calibrated ensemble posterior probability for the winning category.',
            'image': ela_url,
            'value': f'{confidence}%',
        },
    ]


def validate_and_save_upload(file_storage) -> tuple[str, str]:
    filename = file_storage.filename or ''
    if not filename.strip():
        raise ValueError('No file selected. Please choose an image to analyze.')

    _, ext = os.path.splitext(filename)
    ext_lower = ext.lower()
    if ext_lower not in ALLOWED_EXTENSIONS:
        supported = ', '.join(sorted(ALLOWED_EXTENSIONS))
        raise ValueError(f'Unsupported file format "{ext or "unknown"}". Supported formats: {supported}')

    safe_name = secure_filename(filename)
    if not safe_name or '.' not in safe_name:
        safe_name = f'artwork{ext_lower}'

    upload_id = uuid.uuid4().hex
    unique_name = f'{upload_id}_{safe_name}'
    filepath = os.path.join(UPLOADS_DIR, unique_name)
    file_storage.save(filepath)
    return filepath, upload_id


def run_analysis_pipeline(filepath: str, upload_id: str, display_name: str):
    try:
        with Image.open(filepath) as img:
            img.verify()
        with Image.open(filepath) as img:
            width, height = img.size
            image_format = img.format or os.path.splitext(filepath)[1].lstrip('.').upper()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError('The uploaded file could not be decoded as a valid image.') from exc

    file_size_kb = round(os.path.getsize(filepath) / 1024, 1)

    feats, mnv3_emb, telemetry, normalized_array, ela_global_scaled = extract_forensic_features(
        filepath,
        model,
        vit_model=vit_model,
        mnv3_model=mnv3_model,
        guard_model=guard_model,
    )
    ela_filepath = os.path.join(ELA_DIR, f'ela_{upload_id}.png')
    ela_global_scaled.save(ela_filepath, optimize=True)

    if hybrid_bundle is not None:
        probs = predict_hybrid_bundle(hybrid_bundle, feats, mnv3_emb)
        classes = hybrid_bundle['classes']
        pred_idx = int(np.argmax(probs))
        result = classes[pred_idx]
        confidence = round(float(probs[pred_idx]) * 100, 2)
        ai_prob = round(float(probs[0]) * 100, 2)
        real_art_prob = round(float(probs[1]) * 100, 2)
        real_photo_prob = round(float(probs[2]) * 100, 2)
        real_prob = round(real_art_prob + real_photo_prob, 2)
    else:
        confidence, result, normalized_array, ai_prob, real_prob = predict_with_probabilities(ela_filepath)
        real_art_prob = real_prob
        real_photo_prob = 0.0

    pipeline_steps = build_pipeline_steps(
        filepath,
        ela_filepath,
        normalized_array,
        upload_id,
        confidence,
        result,
    )

    uploaded_image_url = url_for('static', filename=static_filename(filepath))
    ela_image_url = url_for('static', filename=static_filename(ela_filepath))
    gc.collect()

    return {
        'uploaded_image_path': uploaded_image_url,
        'ela_image_path': ela_image_url,
        'result': result,
        'is_ai': result == 'AI Generated',
        'confidence': confidence,
        'ai_probability': ai_prob,
        'real_probability': real_prob,
        'real_art_probability': real_art_prob,
        'real_photo_probability': real_photo_prob,
        'telemetry': telemetry,
        'pipeline_steps': pipeline_steps,
        'metadata': {
            'filename': display_name,
            'dimensions': f'{width} x {height} px',
            'width': width,
            'height': height,
            'format': image_format,
            'size_kb': file_size_kb,
        },
    }


def list_sample_artworks():
    samples = []
    categories = (
        ('fake', 'AI Generated', 2),
        ('real', 'Real Art', 2),
        ('photo', 'Real Shot Photograph', 2),
    )
    for category, label, limit in categories:
        folder = os.path.join(TEST_DATASET_DIR, category)
        if not os.path.isdir(folder):
            continue
        files = sorted(
            f for f in os.listdir(folder)
            if os.path.splitext(f)[1].lower() in ALLOWED_EXTENSIONS
        )[:limit]
        for filename in files:
            samples.append({
                'category': category,
                'filename': filename,
                'label': label,
                'title': os.path.splitext(filename)[0].replace('_', ' ').replace('-', ' ')[:42],
                'url': url_for('serve_sample_image', category=category, filename=filename),
            })
    return samples


@app.errorhandler(RequestEntityTooLarge)
def handle_file_too_large(_error):
    message = 'Image exceeds the 16 MB maximum upload limit.'
    if request.path.startswith('/api/'):
        return jsonify({'error': message}), 413
    return render_template(
        'index.html',
        error=message,
        samples=list_sample_artworks(),
        active_page='detector',
    ), 413


@app.route('/', methods=['GET', 'POST'])
def index():
    analysis = None
    error = None

    if request.method == 'POST':
        if 'file' not in request.files:
            error = 'No file uploaded. Please select an image.'
        else:
            file_storage = request.files['file']
            try:
                filepath, upload_id = validate_and_save_upload(file_storage)
                analysis = run_analysis_pipeline(
                    filepath,
                    upload_id,
                    file_storage.filename or os.path.basename(filepath),
                )
            except ValueError as exc:
                error = str(exc)

    return render_template(
        'index.html',
        ela_image_path=analysis['ela_image_path'] if analysis else None,
        uploaded_image_path=analysis['uploaded_image_path'] if analysis else None,
        confidence=analysis['confidence'] if analysis else None,
        result=analysis['result'] if analysis else None,
        pipeline_steps=analysis['pipeline_steps'] if analysis else [],
        analysis=analysis,
        error=error,
        samples=list_sample_artworks(),
        active_page='detector',
    )


@app.route('/api/analyze', methods=['POST'])
def api_analyze():
    if 'file' not in request.files:
        return jsonify({'error': 'No file part included in request.'}), 400

    file_storage = request.files['file']
    filepath = None
    try:
        filepath, upload_id = validate_and_save_upload(file_storage)
        analysis = run_analysis_pipeline(
            filepath,
            upload_id,
            file_storage.filename or os.path.basename(filepath),
        )
        return jsonify(analysis)
    except ValueError as exc:
        if filepath and os.path.exists(filepath):
            os.remove(filepath)
        return jsonify({'error': str(exc)}), 400


@app.route('/api/analyze-sample', methods=['POST'])
def api_analyze_sample():
    payload = request.get_json(silent=True) or {}
    category = payload.get('category', '')
    filename = payload.get('filename', '')

    if category not in {'real', 'fake', 'photo'} or not filename:
        return jsonify({'error': 'Invalid sample selection.'}), 400

    safe_name = os.path.basename(filename)
    source_path = os.path.join(TEST_DATASET_DIR, category, safe_name)
    if not os.path.isfile(source_path):
        return jsonify({'error': 'Sample image not found.'}), 404

    upload_id = uuid.uuid4().hex
    dest_name = f'{upload_id}_{secure_filename(safe_name) or "sample.jpg"}'
    dest_path = os.path.join(UPLOADS_DIR, dest_name)
    with open(source_path, 'rb') as src, open(dest_path, 'wb') as dst:
        dst.write(src.read())

    truth_map = {
        'fake': 'AI Generated',
        'real': 'Real Art',
        'photo': 'Real Shot Photograph',
    }
    try:
        analysis = run_analysis_pipeline(dest_path, upload_id, safe_name)
        analysis['sample_ground_truth'] = truth_map[category]
        return jsonify(analysis)
    except ValueError as exc:
        return jsonify({'error': str(exc)}), 400


@app.route('/api/samples')
def api_samples():
    return jsonify({'samples': list_sample_artworks()})


@app.route('/samples/<category>/<path:filename>')
def serve_sample_image(category: str, filename: str):
    if category not in {'real', 'fake', 'photo'}:
        return jsonify({'error': 'Invalid category.'}), 404
    safe_name = os.path.basename(filename)
    return send_from_directory(os.path.join(TEST_DATASET_DIR, category), safe_name)


@app.route('/dashboard')
def dashboard():
    metrics = load_metrics()
    if metrics and 'accuracy' in metrics and not os.path.exists(COMPARISON_PATH):
        hybrid_acc = metrics.get('hybrid', {}).get('accuracy')
        ensure_comparison_chart(float(metrics['accuracy']), hybrid_acc)

    return render_template(
        'dashboard.html',
        metrics=metrics,
        confusion_matrix_image='confusion_matrix.png',
        domain_confusion_matrix_image='domain_confusion_matrix.png',
        training_curve_image='training_curve.png',
        comparison_image='comparison.png',
        feature_importance_image='feature_importance.png',
        active_page='dashboard',
    )


@app.route('/api/metrics')
def api_metrics():
    metrics = load_metrics()
    if metrics is None:
        return jsonify({'error': 'metrics.json not found'}), 404
    return jsonify(metrics)


@app.route('/overview')
def overview():
    metrics = load_metrics()
    return render_template('overview.html', metrics=metrics, active_page='overview')


@app.route('/home')
def home():
    metrics = load_metrics()
    return render_template('home.html', metrics=metrics, active_page='home')


@app.route('/favicon.ico')
def favicon():
    return send_from_directory(STATIC_DIR, 'favicon.svg', mimetype='image/svg+xml')


@app.route('/health')
def health():
    return jsonify({
        'status': 'ok',
        'model_loaded': model is not None,
        'hybrid_loaded': hybrid_bundle is not None,
        'guard_loaded': guard_model is not None,
        'vit_loaded': vit_model is not None,
        'mnv3_loaded': mnv3_model is not None,
        'runtime': 'tflite' if isinstance(model, LiteCNNModel) else 'keras',
    })


if __name__ == '__main__':
    host = os.environ.get('HOST', '127.0.0.1')
    port = int(os.environ.get('PORT', '5000'))
    app.run(host=host, port=port)
