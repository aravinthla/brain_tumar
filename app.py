import os
import numpy as np
from tensorflow import keras
from tensorflow.keras.preprocessing import image
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename

# ============================
# Config
# ============================
MODEL_PATH = "brain_tumor_classifier.h5"
UPLOAD_FOLDER = "uploads"

# Create uploads folder if not exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# Load model
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at path: {MODEL_PATH}")
model = keras.models.load_model(MODEL_PATH)
print("✅ Model loaded successfully!")

# ============================
# Flask App
# ============================
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# ============================
# Prediction Function
# ============================
def predict_brain_tumor(img_path):
    img = image.load_img(img_path, target_size=(128, 128))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0) / 255.0

    prediction = model.predict(img_array)

    if prediction.shape[1] == 1:
        return "Tumor" if prediction[0][0] > 0.5 else "No Tumor"
    else:
        class_idx = np.argmax(prediction, axis=1)[0]
        return f"Class {class_idx}"  # Replace with class names if available

# ============================
# Routes
# ============================
@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html", result="No file uploaded")

        file = request.files["file"]
        if file.filename == "":
            return render_template("index.html", result="No file selected")

        filepath = os.path.join(app.config["UPLOAD_FOLDER"], secure_filename(file.filename))
        file.save(filepath)

        # Run prediction
        result = predict_brain_tumor(filepath)

    return render_template("index.html", result=result)

# ============================
# Run App
# ============================
if __name__ == "__main__":
    app.run(debug=True)
