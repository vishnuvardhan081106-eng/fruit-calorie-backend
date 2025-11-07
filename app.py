from flask import Flask, request, jsonify
from flask_cors import CORS
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import numpy as np, os
from utils.security import secure_module
from utils.calorie_data import calorie_data

app = Flask(__name__)
CORS(app)

MODEL_PATH = "model/mobilenetv2_fruit.keras"
IMG_SIZE = (160, 160)

# Load model if available
model = None
if os.path.exists(MODEL_PATH):
    model = load_model(MODEL_PATH)
    print("✅ Model loaded successfully!")
else:
    print("⚠️ Model file missing! Please add mobilenetv2_fruit.keras to /model/ folder.")

@app.route('/')
def home():
    return jsonify({
        "message": "🍎 Real-Time Food Calorie Estimator API",
        "usage": "POST /predict with an image file",
        "health_check": "/health"
    })

@app.route('/health')
def health():
    return jsonify({"status": "ok"}), 200

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Add mobilenetv2_fruit.keras to /model/ folder."}), 500

    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    img_path = "temp.jpg"
    file.save(img_path)

    img = image.load_img(img_path, target_size=IMG_SIZE)
    img_array = image.img_to_array(img)
    img_array = preprocess_input(img_array)
    pred = model.predict(np.expand_dims(img_array, axis=0))
    cls_idx = np.argmax(pred)
    fruit = list(calorie_data.keys())[cls_idx % len(calorie_data)]
    calorie = calorie_data.get(fruit, "N/A")

    # Encrypt report
    security = secure_module()
    report = f"Fruit: {fruit}, Calories: {calorie} kcal"
    encrypted = security.encrypt_text(report)

    return jsonify({
        "fruit": fruit,
        "calories": calorie,
        "encrypted_report": encrypted.decode()
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=int(os.environ.get('PORT', 5000)))
