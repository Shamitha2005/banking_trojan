from flask import Flask, render_template, request
import os
import pickle
from feature_extractor import extract_features

app = Flask(__name__)

# Folder to store uploaded APKs
UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load trained ML model
model = pickle.load(open("model.pkl", "rb"))

# Home page
@app.route("/")
def home():
    return render_template("index.html")

# Prediction route
@app.route("/predict", methods=["POST"])
def predict():
    if "apkfile" not in request.files:
        return render_template("index.html", result="No file uploaded")

    apk_file = request.files["apkfile"]

    if apk_file.filename == "":
        return render_template("index.html", result="No file selected")

    # Save APK
    apk_path = os.path.join(app.config["UPLOAD_FOLDER"], apk_file.filename)
    apk_file.save(apk_path)

    # Feature extraction
    features = extract_features(apk_path)

    # ML prediction
    prediction = model.predict([features])[0]

    # Result handling
    if prediction == 1:
        result = "Banking Trojan Detected"
        result_class = "trojan"
    else:
        result = "Benign Application"
        result_class = "benign"

    return render_template(
        "index.html",
        result=result,
        result_class=result_class
    )

# Run app
if __name__ == "__main__":
    if not os.path.exists(UPLOAD_FOLDER):
        os.makedirs(UPLOAD_FOLDER)

    app.run(debug=True)
