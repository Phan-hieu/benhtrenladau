from flask import Flask, render_template, request, redirect, url_for, send_from_directory
from werkzeug.utils import secure_filename
import os
import numpy as np
from PIL import Image, ImageOps
import io
import tensorflow as tf
import cv2

app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 8 * 1024 * 1024  # 8 MB
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# ---- Configuration ----
MODEL_PATH = 'models/mobilenetv2_model.h5'
IMAGE_SIZE = (224, 224)  # typical MobileNetV2 input
MODEL_NAME = "MobileNetV2"

# ---- Get class names from dataset (same order as ImageDataGenerator) ----
def get_class_names_from_dataset():
    """Lấy thứ tự lớp từ dataset theo thứ tự alphabet (giống ImageDataGenerator)"""
    dataset_dir = 'dataset/train'
    if os.path.exists(dataset_dir):
        class_dirs = [d for d in os.listdir(dataset_dir) 
                     if os.path.isdir(os.path.join(dataset_dir, d))]
        class_dirs.sort()  # Sắp xếp alphabet (giống ImageDataGenerator)
        return class_dirs
    else:
        # Fallback nếu không tìm thấy dataset
        return ["angular leafspot", "healthy", "leaf Scorch", "leafspot"]

CLASS_NAMES = get_class_names_from_dataset()
print(f"📋 Class names (theo thứ tự): {CLASS_NAMES}")

# ---- Load model ----
model = None
try:
    model = tf.keras.models.load_model(MODEL_PATH)
    print("✅ Model loaded:", MODEL_PATH)
    
    # Kiểm tra số lớp của model
    if hasattr(model, 'output_shape'):
        output_shape = model.output_shape
        if isinstance(output_shape, list):
            output_shape = output_shape[0]
        num_classes = output_shape[-1] if output_shape else None
        if num_classes:
            print(f"📊 Model có {num_classes} lớp đầu ra")
            if num_classes != len(CLASS_NAMES):
                print(f"⚠️  CẢNH BÁO: Số lớp trong model ({num_classes}) không khớp với số lớp trong CLASS_NAMES ({len(CLASS_NAMES)})")
except Exception as e:
    print(f"❌ Could not load model: {e}")
    model = None

# ---- Helpers: preprocessing ----
def preprocess_image_pil(pil_img):
    # Ensure RGB
    if pil_img.mode != 'RGB':
        pil_img = pil_img.convert('RGB')
    # Tương thích với Pillow 10+ (Image.ANTIALIAS đã deprecated)
    try:
        resample = Image.Resampling.LANCZOS
    except AttributeError:
        resample = Image.LANCZOS
    img = ImageOps.fit(pil_img, IMAGE_SIZE, resample)
    arr = np.asarray(img).astype('float32') / 255.0
    # Model được train với rescale=1./255 (giá trị 0-1), KHÔNG dùng preprocess_input
    # Nên chỉ cần chia cho 255, không cần preprocess_input của MobileNetV2
    # (preprocess_input sẽ chuyển sang range -1 đến 1, không khớp với cách train)
    arr = np.expand_dims(arr, 0)
    return arr

# ---- Helpers: quality checks ----
def compute_quality_info(pil_img):
    """
    Compute a simple quality score (0-100) and warnings:
      - Blur (variance of Laplacian)
      - Too small resolution
      - Too dark or too bright
    """
    warnings = []
    # convert to OpenCV BGR
    img_cv = cv2.cvtColor(np.array(pil_img.convert('RGB')), cv2.COLOR_RGB2BGR)

    h, w = img_cv.shape[:2]
    # resolution score
    res_score = min(1.0, (w * h) / (1024*768))  # baseline 1024x768
    if w * h < 200*200:
        warnings.append("Kích thước ảnh quá nhỏ; kết quả có thể kém chính xác.")
    # brightness score
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray)) / 255.0
    brightness_score = 1.0 - abs(0.5 - mean_brightness)  # best near 0.5
    if mean_brightness < 0.15:
        warnings.append("Ảnh quá tối.")
    if mean_brightness > 0.9:
        warnings.append("Ảnh quá sáng.")

    # blur detection: variance of Laplacian
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    var_lap = float(lap.var())
    # heuristics: >100 sharp, 20-100 acceptable, <20 blurry
    if var_lap < 20:
        blur_score = 0.2
        warnings.append("Ảnh bị mờ — có thể ảnh out-of-focus.")
    elif var_lap < 80:
        blur_score = 0.6
    else:
        blur_score = 1.0

    # Combine into 0-100
    combined = (0.5 * res_score + 0.3 * brightness_score + 0.2 * blur_score)
    score_100 = int(round(combined * 100))
    # grade
    if score_100 >= 85:
        grade = "A"
    elif score_100 >= 70:
        grade = "B"
    elif score_100 >= 50:
        grade = "C"
    else:
        grade = "D"

    return {
        "score": score_100,
        "grade": grade,
        "warnings": warnings,
        "details": {
            "resolution": f"{w}x{h}",
            "brightness_mean": round(mean_brightness, 3),
            "laplacian_var": round(var_lap, 3)
        }
    }

# ---- Disease descriptions (you chose to include them) ----
DISEASE_DESCRIPTIONS = {
    "angular leafspot": "Angular leaf spot: Vết bệnh có hình góc cạnh, thường do vi khuẩn gây ra; lá có thể bị khô và rách.",
    "healthy": "Healthy: Lá không có dấu hiệu bệnh lý, cấu trúc và màu sắc bình thường.",
    "leaf Scorch": "Leaf Scorch: Các mép lá bị thâm và cháy, thường do môi trường khô nóng hoặc nhiễm khuẩn/nấm.",
    "leafspot": "Leafspot: Đốm trên lá với các vòng giới hạn, có thể là triệu chứng của nhiều loại nấm."
}

# ---- Routes ----
@app.route('/', methods=['GET'])
def index():
    return render_template('predict.html', result=None, uploaded_image=None, error=None)

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return render_template('predict.html', error="Không có file nào được gửi.", result=None)

    file = request.files['file']
    if file.filename == '':
        return render_template('predict.html', error="Vui lòng chọn ảnh.", result=None)

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    # avoid overwrite: add suffix if exists
    base, ext = os.path.splitext(filename)
    counter = 1
    while os.path.exists(save_path):
        filename = f"{base}_{counter}{ext}"
        save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        counter += 1

    file.seek(0)
    file.save(save_path)

    # open image
    try:
        pil_img = Image.open(save_path)
    except Exception as e:
        return render_template('predict.html', error=f"Không thể mở ảnh: {e}", result=None)

    # compute quality info
    quality_info = compute_quality_info(pil_img)

    # If you want to enforce quality threshold, you could return an error here.
    # For now we always predict but show warnings.
    if model is None:
        return render_template('predict.html', error="Model chưa được nạp trên server.", result=None)

    # preprocess and predict
    x = preprocess_image_pil(pil_img)
    preds = model.predict(x, verbose=0)[0]  # shape (num_classes,)
    
    # Debug: In ra raw predictions
    print(f"\n🔍 Raw predictions: {preds}")
    print(f"📋 Class names: {CLASS_NAMES}")
    
    # ensure preds length matches
    if len(preds) != len(CLASS_NAMES):
        print(f"⚠️  WARNING: preds length ({len(preds)}) != CLASS_NAMES length ({len(CLASS_NAMES)})")
        # handle mismatch gracefully
        # try softmax if model output is logits
        try:
            probs = tf.nn.softmax(preds).numpy()
        except Exception:
            probs = preds / np.sum(preds)
    else:
        # Đảm bảo probs là probability distribution
        if np.sum(preds) > 1.1 or np.sum(preds) < 0.9:  # Nếu chưa normalize
            probs = tf.nn.softmax(preds).numpy() if hasattr(tf.nn, 'softmax') else preds / np.sum(preds)
        else:
            probs = preds
    
    # Debug: In ra probabilities sau khi normalize
    print(f"📊 Probabilities: {probs}")
    print(f"📊 Sum of probabilities: {np.sum(probs)}")
    
    # Tạo danh sách tất cả các bệnh với xác suất, sắp xếp theo thứ tự giảm dần
    all_predictions = []
    for idx, class_name in enumerate(CLASS_NAMES):
        all_predictions.append({
            "class": class_name,
            "confidence": float(probs[idx])
        })
        print(f"  - {class_name}: {probs[idx]:.4f} ({probs[idx]*100:.2f}%)")
    
    # Sắp xếp theo confidence giảm dần
    all_predictions.sort(key=lambda x: x["confidence"], reverse=True)
    
    top_idx = int(np.argmax(probs))
    top_conf = float(probs[top_idx])
    pred_class = CLASS_NAMES[top_idx]
    
    print(f"🎯 Top prediction: {pred_class} ({top_conf*100:.2f}%)\n")

    result = {
        "class": pred_class,
        "confidence": top_conf,
        "all_predictions": all_predictions,  # Thêm danh sách tất cả các dự đoán
        "model_used": MODEL_NAME,
        "quality_info": {
            "score": quality_info["score"],
            "grade": quality_info["grade"]
        },
        "quality_warnings": quality_info["warnings"]
    }

    uploaded_image_url = url_for('static', filename=f'uploads/{filename}')
    # render template with result
    return render_template('predict.html',
                           result=result,
                           uploaded_image=uploaded_image_url,
                           error=None,
                           disease_descriptions=DISEASE_DESCRIPTIONS)

# static uploads serving is automatic via 'static' folder in Flask

if __name__ == '__main__':
    app.run(debug=True, port=5000)
