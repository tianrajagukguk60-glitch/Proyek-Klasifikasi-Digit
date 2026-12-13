import os
import base64
import sqlite3
import pickle
import json
from datetime import datetime
from flask import Flask, request, jsonify, render_template
from preprocessing_final import gambar_ke_fitur_final
from flask import Flask, request, jsonify, render_template, redirect, url_for

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB

DB_PATH = "log_prediksi.db"
MODEL_PATH = "model_mlp_final.pkl"
METADATA_PATH = "model_metadata.json"
DEFAULT_THRESHOLD = 0.55

if os.path.exists(METADATA_PATH):
    try:
        with open(METADATA_PATH, "r", encoding="utf-8") as meta_file:
            DEFAULT_THRESHOLD = float(json.load(meta_file).get("threshold", DEFAULT_THRESHOLD))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass

THRESHOLD = float(os.environ.get("DIGIT_THRESHOLD", str(DEFAULT_THRESHOLD)))
if not 0.0 <= THRESHOLD <= 1.0:
    raise ValueError("DIGIT_THRESHOLD harus berada pada rentang 0 sampai 1.")

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg"}

# ==============================================================================
# 1. MUAT MODEL FINAL & INISIALISASI DATABASE SQLITE
# ==============================================================================
with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            waktu TEXT NOT NULL,
            nama_file TEXT NOT NULL,
            prediksi TEXT NOT NULL,
            keyakinan REAL NOT NULL,
            status TEXT NOT NULL
        )
    """)
    conn.commit()
    conn.close()


init_db()


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def simpan_log(nama_file, prediksi, keyakinan, status):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    waktu_sekarang = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    c.execute(
        "INSERT INTO logs (waktu, nama_file, prediksi, keyakinan, status) VALUES (?, ?, ?, ?, ?)",
        (waktu_sekarang, nama_file, str(prediksi), float(keyakinan), status),
    )
    conn.commit()
    conn.close()


def ambil_semua_log():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT waktu, nama_file, prediksi, keyakinan, status FROM logs ORDER BY id DESC LIMIT 20")
    rows = c.fetchall()
    conn.close()
    return rows

def hapus_semua_log():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("DELETE FROM logs")
    c.execute("DELETE FROM sqlite_sequence WHERE name='logs'")
    conn.commit()
    conn.close()

# ==============================================================================
# 2. PRAPROSES ADAPTIF UNTUK FLASK
# ==============================================================================
def praproses_untuk_api(file_stream):
    """Gunakan preprocessing yang sama persis saat training dan saat prediksi."""
    return gambar_ke_fitur_final(file_stream.read())


# ==============================================================================
# 3. ROUTE HALAMAN WEB (TABLER VIA templates/index.html) & ENDPOINT /predict
# ==============================================================================
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", logs=ambil_semua_log(), threshold=THRESHOLD)


@app.route("/predict", methods=["POST"])
def predict():
    is_json_request = request.accept_mimetypes.best == "application/json" and not request.form

    if "file" not in request.files or request.files["file"].filename == "":
        msg = "Tidak ada file yang diunggah."
        if is_json_request:
            return jsonify({"error": msg}), 400
        return render_template("index.html", error=msg, logs=ambil_semua_log(), threshold=THRESHOLD), 400

    file = request.files["file"]

    if not allowed_file(file.filename):
        msg = "Format file tidak didukung. Gunakan PNG, JPG, atau JPEG."
        if is_json_request:
            return jsonify({"error": msg}), 400
        return render_template("index.html", error=msg, logs=ambil_semua_log(), threshold=THRESHOLD), 400

    try:
        file_bytes = file.read()
        img_b64 = base64.b64encode(file_bytes).decode("utf-8")
        file.stream.seek(0)

        fitur = praproses_untuk_api(file.stream)
    except ValueError as e:
        msg = str(e)
        if is_json_request:
            return jsonify({"error": msg}), 400
        return render_template("index.html", error=msg, logs=ambil_semua_log(), threshold=THRESHOLD), 400
    except Exception as e:
        msg = f"Gambar tidak dapat dibaca: {str(e)}"
        if is_json_request:
            return jsonify({"error": msg}), 400
        return render_template("index.html", error=msg, logs=ambil_semua_log(), threshold=THRESHOLD), 400

    proba = model.predict_proba(fitur)[0]
    prediksi = int(proba.argmax())
    keyakinan = float(proba.max())
    status = "otomatis" if keyakinan >= THRESHOLD else "perlu dicek manual"

    simpan_log(file.filename, prediksi, keyakinan, status)

    if is_json_request:
        return jsonify({
            "prediksi": prediksi,
            "keyakinan": round(keyakinan, 4),
            "status": status,
        }), 200

    hasil = {
        "nama_file": file.filename,
        "prediksi": prediksi,
        "keyakinan": keyakinan,
        "status": status,
        "img_data": img_b64,
    }
    return render_template("index.html", hasil=hasil, logs=ambil_semua_log(), threshold=THRESHOLD)

@app.route("/reset-logs", methods=["POST"])
def reset_logs():
    hapus_semua_log()
    return redirect(url_for("index"))

if __name__ == "__main__":
    app.run(debug=True, port=5000)