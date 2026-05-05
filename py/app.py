from flask import Flask, render_template, request, Response
from werkzeug.utils import secure_filename
import os, cv2, joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from skimage.feature import hog

# ==================================================
# FLASK CONFIG
# ==================================================
app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ==================================================
# PREPROCESSING
# ==================================================
def preprocess(img):
    h, w = img.shape[:2]

    # Crop tengah
    img = img[h//4:h*3//4, w//4:w*3//4]

    # Normalisasi cahaya
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[:, :, 2] = cv2.equalizeHist(hsv[:, :, 2])
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    # Blur
    img = cv2.GaussianBlur(img, (5, 5), 0)
    return img


# ==================================================
# EKSTRAKSI FITUR
# ==================================================
def extract_features(img):
    img = preprocess(img)

    try:
        img = cv2.resize(img, (128, 128))
    except:
        return np.zeros(100)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    hog_feat = hog(
        gray,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True
    )

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv_hist = cv2.calcHist(
        [hsv], [0, 1, 2], None,
        [8, 8, 8],
        [0, 180, 0, 256, 0, 256]
    ).flatten()

    rgb_hist = np.concatenate([
        cv2.calcHist([img], [2], None, [16], [0, 256]).flatten(),
        cv2.calcHist([img], [1], None, [16], [0, 256]).flatten(),
        cv2.calcHist([img], [0], None, [16], [0, 256]).flatten()
    ])

    return np.hstack([hog_feat, hsv_hist, rgb_hist])


# ==================================================
# LOAD DATASET
# ==================================================
def load_dataset(path="garbage_classification"):
    X, y = [], []
    if not os.path.exists(path):
        raise RuntimeError("Dataset tidak ditemukan!")

    categories = sorted([
        d for d in os.listdir(path)
        if os.path.isdir(os.path.join(path, d))
    ])

    for idx, category in enumerate(categories):
        folder = os.path.join(path, category)

        for img_name in os.listdir(folder):
            img_path = os.path.join(folder, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue

            feat = extract_features(img)
            if feat.size < 50:
                continue

            X.append(feat)
            y.append(idx)

    return np.array(X), np.array(y), categories


# ==================================================
# TRAIN / LOAD MODEL
# ==================================================
def train_model():
    model_path = "model_sampah.pkl"

    if os.path.exists(model_path):
        print("✔ Memuat model...")
        clf, categories = joblib.load(model_path)
        return clf, categories

    print("⚠ Melatih model baru...")
    X, y, categories = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    clf = SVC(kernel="rbf", C=8, gamma="scale", probability=True)
    clf.fit(X_train, y_train)

    acc = accuracy_score(y_test, clf.predict(X_test))
    print("🎯 Akurasi:", acc)

    joblib.dump((clf, categories), model_path)
    return clf, categories


clf, categories = train_model()


# ==================================================
# ORGANIK / ANORGANIK LOGIC
# ==================================================
def to_two_class(label):
    """ Hanya biological = organik, lainnya = anorganik """
    if label.lower() == "biological":
        return "Organik"
    return "Anorganik"


# ==================================================
# ROUTE INDEX
# ==================================================
@app.route("/", methods=["GET", "POST"])
def index():
    filename = None
    result = None
    confidence = None

    if request.method == "POST":
        file = request.files.get("file")
        if not file:
            return render_template("index.html")

        filename = secure_filename(file.filename.replace(" ", "_"))
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)

        img = cv2.imread(path)
        feat = extract_features(img).reshape(1, -1)

        probs = clf.predict_proba(feat)[0]
        pred_idx = np.argmax(probs)
        confidence = round(float(probs[pred_idx] * 100), 2)

        if confidence < 40:
            result = "Tidak dikenali"
        else:
            label = categories[pred_idx]
            result = to_two_class(label)

        return render_template("index.html",
                               result=result,
                               filename=filename,
                               confidence=confidence)

    return render_template("index.html")


# ==================================================
# KAMERA
# ==================================================
@app.route("/camera")
def camera():
    return render_template("camera.html")


def gen_frames():
    cap = cv2.VideoCapture(0)

    while True:
        ret, frame = cap.read()
        frame = cv2.flip(frame, 1) 
        if not ret:
            break

        feat = extract_features(frame).reshape(1, -1)

        probs = clf.predict_proba(feat)[0]
        pred_idx = np.argmax(probs)
        conf = float(probs[pred_idx] * 100)

        if conf < 40:
            text = "Tidak dikenali"
            color = (0, 0, 255)
        else:
            label = categories[pred_idx]
            jenis = to_two_class(label)
            text = f"{jenis} - {conf:.1f}%"
            color = (0, 255, 0) if jenis == "Organik" else (255, 150, 0)

        cv2.putText(frame, text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        _, buffer = cv2.imencode(".jpg", frame)
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" +
               buffer.tobytes() + b"\r\n")

    cap.release()


@app.route("/video_feed")
def video_feed():
    return Response(gen_frames(),
                    mimetype="multipart/x-mixed-replace; boundary=frame")


# ==================================================
# RUN
# ==================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
