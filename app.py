import os
import json
import random
import pickle
import sqlite3
import traceback
import re
import numpy as np
import nltk
import math  # [BARU] Wajib buat hitung jarak GPS
import tensorflow as tf

# Library Flask & Server
from flask import Flask, request, jsonify
from flask_cors import CORS
from werkzeug.utils import secure_filename

# Library AI & Image Processing
from nltk.stem import WordNetLemmatizer
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image

app = Flask(__name__)
CORS(app) # Biar Flutter bisa akses

print(">>> STARTING SIGI SUPER SERVER (CHAT + VISION + MAPPING) <<<")

# ========================================================
# 1. KONFIGURASI FILE & UPLOAD
# ========================================================
UPLOAD_FOLDER = 'static/uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# ========================================================
# 2. SETUP DATABASE (USER + LAPORAN)
# ========================================================
DB_NAME = "sigi_users.db"

def init_db():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    
    # Tabel User
    c.execute('''CREATE TABLE IF NOT EXISTS users
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  name TEXT, 
                  email TEXT UNIQUE, 
                  password TEXT)''')

    # [BARU] Tabel Laporan Banjir
    # Kita simpan lat, long, foto, status, dan kapan lapornya
    c.execute('''CREATE TABLE IF NOT EXISTS reports
                 (id INTEGER PRIMARY KEY AUTOINCREMENT, 
                  lat REAL, 
                  long REAL, 
                  image_path TEXT,
                  status TEXT,       -- 'verified', 'pending', 'rejected'
                  confidence REAL,   -- Skor keyakinan AI
                  timestamp DATETIME DEFAULT CURRENT_TIMESTAMP)''')
    
    conn.commit()
    conn.close()
    print("✅ DATABASE USER & LAPORAN SIAP!")

init_db()

# ========================================================
# 3. LOAD AI ENGINE (DUA OTAK)
# ========================================================

# --- A. OTAK CHATBOT ---
chatbot_ready = False
chatbot_model = None
try:
    nltk.download("punkt", quiet=True)
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)
    lemmatizer = WordNetLemmatizer()

    print("⚙️ [1/2] Memuat Model Chatbot...")
    chatbot_model = load_model("chatbot_sigi_model.h5")
    words = pickle.load(open("words.pkl", "rb"))
    classes = pickle.load(open("classes.pkl", "rb"))

    with open("intents.json", "r", encoding="utf-8") as f:
        intents_data = json.load(f)
        if "intents" in intents_data:
            intents_data = intents_data["intents"]

    chatbot_ready = True
    print("✅ CHATBOT SIAP!")
except Exception as e:
    print(f"❌ CHATBOT GAGAL LOAD: {e}")

# --- B. OTAK VISION (BANJIR) ---
flood_model = None
try:
    print("⚙️ [2/2] Memuat Model Banjir V4...")
    flood_model = load_model("model_banjir_final_v4.h5")
    print("✅ VISION BANJIR SIAP!")
except Exception as e:
    print(f"❌ MODEL BANJIR GAGAL LOAD: {e}")

# ========================================================
# 4. FUNGSI BANTUAN (HELPER)
# ========================================================

# [BARU] Rumus Haversine (Hitung Jarak Antar Titik GPS)
def hitung_jarak(lat1, lon1, lat2, lon2):
    R = 6371 # Radius bumi (km)
    dLat = math.radians(lat2 - lat1)
    dLon = math.radians(lon2 - lon1)
    a = math.sin(dLat/2) * math.sin(dLat/2) + \
        math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * \
        math.sin(dLon/2) * math.sin(dLon/2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
    d = R * c
    return d * 1000 # Return dalam METER

# Helper Chatbot
def clean_up_sentence(sentence):
    sentence_words = nltk.word_tokenize(sentence)
    sentence_words = [lemmatizer.lemmatize(word.lower()) for word in sentence_words]
    return sentence_words

def bow(sentence, words):
    sentence_words = clean_up_sentence(sentence)
    bag = [0] * len(words)
    for s in sentence_words:
        for i, w in enumerate(words):
            if w == s: bag[i] = 1
    return np.array(bag)

def predict_class(sentence, model):
    p = bow(sentence, words)
    res = model.predict(np.array([p]), verbose=0)[0]
    results = [[i, r] for i, r in enumerate(res) if r > 0.25]
    results.sort(key=lambda x: x[1], reverse=True)
    return [{"intent": classes[r[0]], "probability": str(r[1])} for r in results]

def get_response(ints, intents_json):
    if not ints or float(ints[0]['probability']) < 0.70:
        return "Maaf, saya kurang paham. Bisa gunakan bahasa yang lebih sederhana? 🙏"
    tag = ints[0]['intent']
    for i in intents_json:
        if i['tag'] == tag: return random.choice(i['responses'])
    return "Maaf, error mengambil jawaban."

# Helper Gambar
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = img_array / 255.0
    img_array = np.expand_dims(img_array, axis=0) 
    return img_array

# ========================================================
# 5. API ROUTES
# ========================================================

@app.route("/", methods=['GET'])
def home():
    return jsonify({
        "status": "Online",
        "chatbot": "Ready" if chatbot_ready else "Offline",
        "vision": "Ready" if flood_model else "Offline"
    })

# --- AUTH ROUTES ---
@app.route('/register', methods=['POST'])
def register():
    try:
        data = request.json
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("INSERT INTO users (name, email, password) VALUES (?, ?, ?)", 
                  (data['name'], data['email'], data['password']))
        conn.commit()
        return jsonify({"message": "Registrasi Berhasil!"}), 201
    except sqlite3.IntegrityError:
        return jsonify({"message": "Email sudah terdaftar!"}), 400
    except Exception as e:
        return jsonify({"message": str(e)}), 500
    finally:
        conn.close()

@app.route('/login', methods=['POST'])
def login():
    try:
        data = request.json
        conn = sqlite3.connect(DB_NAME)
        c = conn.cursor()
        c.execute("SELECT * FROM users WHERE email=? AND password=?", (data['email'], data['password']))
        user = c.fetchone()
        conn.close()
        if user:
            return jsonify({"message": "Login Sukses", "user": {"id": user[0], "name": user[1]}}), 200
        return jsonify({"message": "Email/Password Salah"}), 401
    except Exception as e:
        return jsonify({"message": str(e)}), 500

# --- CHATBOT ROUTE ---
@app.route("/chat", methods=["POST"])
def chat():
    if not chatbot_ready: return jsonify({"response": "Bot Error."}), 500
    data = request.get_json(silent=True)
    message = data.get("message")
    if not message: return jsonify({"response": "..."}), 400
    ints = predict_class(message, chatbot_model)
    res = get_response(ints, intents_data)
    return jsonify({"response": res})

# --- LAPOR BANJIR ROUTE (UPDATED) ---
@app.route('/api/lapor', methods=['POST'])
def lapor_banjir():
    if 'foto' not in request.files:
        return jsonify({'status': 'error', 'message': 'Mana fotonya?'}), 400
    
    file = request.files['foto']
    # Pastikan lat long ada, kalau testing pake postman bisa kosong
    lat = request.form.get('lat')
    long = request.form.get('long')

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        if flood_model:
            try:
                processed_img = preprocess_image(filepath)
                prediction = flood_model.predict(processed_img)
                score = float(prediction[0][0]) 

                # LOGIC: < 0.5 = BANJIR (0), > 0.5 = NORMAL (1)
                if score < 0.5:
                    label = "Banjir"
                    confidence = (1 - score) * 100
                    
                    if confidence > 90:
                        status = "verified"
                        msg = "WASPADA! Banjir Valid Terdeteksi."
                    else:
                        status = "pending"
                        msg = "Terdeteksi Banjir (Ragu). Menunggu konfirmasi Admin."
                else:
                    label = "Aman"
                    confidence = score * 100
                    status = "rejected"
                    msg = "Lokasi Aman. Laporan ditutup."

                # [BARU] SIMPAN KE DATABASE (Kalau bukan rejected)
                if status != "rejected" and lat and long:
                    try:
                        conn = sqlite3.connect(DB_NAME)
                        c = conn.cursor()
                        c.execute("INSERT INTO reports (lat, long, image_path, status, confidence) VALUES (?, ?, ?, ?, ?)",
                                  (float(lat), float(long), filename, status, float(confidence)))
                        conn.commit()
                        conn.close()
                        print(f"💾 Laporan disimpan: {status} di {lat}, {long}")
                    except Exception as e:
                        print(f"⚠️ Gagal simpan DB: {e}")

                return jsonify({
                    'status': 'success',
                    'result': {
                        'label': label,
                        'confidence': round(confidence, 2),
                        'status_laporan': status
                    },
                    'message': msg
                })

            except Exception as e:
                print(f"Error Vision: {e}")
                return jsonify({'status': 'error', 'message': 'Gagal memproses gambar'}), 500
        else:
            return jsonify({'status': 'error', 'message': 'Model Banjir belum siap'}), 500

    return jsonify({'status': 'error', 'message': 'Format file salah'}), 400

# --- [BARU] MAP DATA ROUTE (LOGIC WAZE) ---
@app.route('/api/map-data', methods=['GET'])
def get_map_data():
    conn = sqlite3.connect(DB_NAME)
    c = conn.cursor()
    # Ambil semua laporan yang verified
    c.execute("SELECT id, lat, long FROM reports WHERE status='verified'")
    data = c.fetchall()
    conn.close()

    # LOGIC CLUSTERING (ALGORITMA WAZE SEDERHANA)
    processed_ids = []
    output_markers = [] # Titik biasa (Pin)
    output_circles = [] # Zona Merah (Layer)

    points = [{'id': row[0], 'lat': row[1], 'long': row[2]} for row in data]

    for i, p1 in enumerate(points):
        if p1['id'] in processed_ids:
            continue
            
        # Cari tetangga dalam radius 100 meter
        neighbors = [p1]
        for p2 in points[i+1:]:
            if p2['id'] not in processed_ids:
                jarak = hitung_jarak(p1['lat'], p1['long'], p2['lat'], p2['long'])
                if jarak < 100: # Radius 100 meter
                    neighbors.append(p2)
        
        # JIKA > 5 LAPORAN -> JADI ZONA MERAH (CIRCLE)
        if len(neighbors) >= 5:
            avg_lat = sum(p['lat'] for p in neighbors) / len(neighbors)
            avg_long = sum(p['long'] for p in neighbors) / len(neighbors)
            
            output_circles.append({
                'center': {'lat': avg_lat, 'long': avg_long},
                'radius': 150, # Visual lingkaran merah
                'count': len(neighbors)
            })
            
            # Tandai sbg processed biar gak muncul double
            for n in neighbors: processed_ids.append(n['id'])
                
        else:
            # Jika < 5 -> JADI PIN BIASA
            output_markers.append({
                'id': p1['id'],
                'lat': p1['lat'],
                'long': p1['long']
            })
            processed_ids.append(p1['id'])

    return jsonify({
        'markers': output_markers,
        'circles': output_circles
    })

# ========================================================
# 6. JALANKAN SERVER
# ========================================================
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)