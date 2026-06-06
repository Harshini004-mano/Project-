"""
RetinalAI — Advanced Eye Disease Detection System
Backend: Python Flask + JSON Database
Features: Patient Register/Login, Admin Register/Login, Prediction History per user
"""

import os, json, uuid, time, hashlib
from datetime import datetime
from pathlib import Path
from flask import Flask, request, jsonify, render_template, send_from_directory, session
from werkzeug.utils import secure_filename

import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image

# ─── APP CONFIG ─────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = "retinalai_secret_2024"
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

UPLOAD_FOLDER = Path("uploads")
DB_FILE       = Path("database/db.json")
MODEL_PATH    = Path("model/retinal_model.pt")
ALLOWED_EXTS  = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.webp'}
IMG_SIZE      = 224
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")

UPLOAD_FOLDER.mkdir(exist_ok=True)
Path("database").mkdir(exist_ok=True)
Path("static").mkdir(exist_ok=True)

# ─── DISEASE DATA ────────────────────────────────────────────────
CLASS_INFO = {
    "cataract": {
        "label": "Cataract", "status": "ABNORMAL", "icon": "☁️", "color": "#eccc68",
        "description": "Clouding of the eye's natural lens causing blurry vision.",
        "precautions": [
            "Consult an ophthalmologist for surgery evaluation",
            "Use brighter lighting at home",
            "Wear anti-glare sunglasses",
            "Regular eye pressure monitoring",
            "Manage blood sugar if diabetic"
        ],
        "foods": ["Blueberries - rich in antioxidants", "Spinach - contains Lutein",
                  "Salmon - Omega-3 for lens health", "Almonds - Vitamin E protection"],
        "medicine": "Lanosterol Eye Drops, Eye-Vit (AM/PM)."
    },
    "diabetic_retinopathy": {
        "label": "Diabetic Retinopathy", "status": "ABNORMAL", "icon": "🩸", "color": "#ff4757",
        "description": "Damage to retinal blood vessels caused by diabetes mellitus.",
        "precautions": [
            "Control blood sugar levels strictly",
            "Schedule regular ophthalmology checkups every 6 months",
            "Maintain healthy blood pressure (< 130/80 mmHg)",
            "Avoid smoking and excessive alcohol",
            "Consult a retinal specialist immediately"
        ],
        "foods": ["Leafy greens (Spinach, Kale) - controls blood sugar",
                  "Citrus fruits & Berries - rich in Vitamin C",
                  "Nuts and Seeds (Walnuts, Chia) - retinal health",
                  "Fatty fish (Salmon) - rich in Omega-3"],
        "medicine": "Lucentis Injections, Metformin 500mg control."
    },
    "glaucoma": {
        "label": "Glaucoma", "status": "ABNORMAL", "icon": "👁", "color": "#ffa502",
        "description": "Eye condition damaging the optic nerve, often from elevated eye pressure.",
        "precautions": [
            "Use prescribed eye drops consistently",
            "Monitor intraocular pressure regularly",
            "Avoid high-impact activities that raise eye pressure",
            "Sleep with head slightly elevated",
            "Follow up with ophthalmologist every 3–6 months"
        ],
        "foods": ["Peaches and Blueberries - protect optic nerves",
                  "Dark leafy greens - helps lower eye pressure",
                  "Green tea - rich in flavonoids",
                  "Carrots and Sweet potatoes - Vitamin A for nerve health"],
        "medicine": "Timolol 0.5% Drops, Latanoprost."
    },
    "macular_degeneration": {
        "label": "Macular Degeneration", "status": "ABNORMAL", "icon": "🔵", "color": "#4fc3f7",
        "description": "Age-related deterioration of the macula, causing loss of central vision.",
        "precautions": [
            "Take AREDS2 nutritional supplements if advised",
            "Use UV-protective sunglasses outdoors",
            "Eat a diet rich in leafy greens and fish",
            "Stop smoking immediately",
            "See a retinal specialist for anti-VEGF injections"
        ],
        "foods": ["Carrots and Bell peppers - Beta-carotene sources",
                  "Eggs - Lutein and Zeaxanthin protect the macula",
                  "Oranges, Kiwis, Grapefruit - packed with Vitamin C",
                  "Almonds and Sunflower seeds - Vitamin E"],
        "medicine": "PreserVision AREDS 2 formula, High Zinc Supplements."
    },
    "normal": {
        "label": "Normal", "status": "HEALTHY", "icon": "✅", "color": "#2ed573",
        "description": "No signs of retinal disease detected. The fundus appears healthy.",
        "precautions": [
            "Continue routine eye exams annually",
            "Maintain a balanced diet rich in vitamins A, C, E",
            "Protect eyes from UV light with sunglasses",
            "Limit screen time and practice the 20-20-20 rule",
            "Stay physically active to support overall eye health"
        ],
        "foods": [],
        "medicine": "No medication required."
    }
}

# ─── MODEL LOADING ───────────────────────────────────────────────
model = None
class_names = list(CLASS_INFO.keys())

def load_model():
    global model, class_names
    if not MODEL_PATH.exists():
        print("⚠ Model not found — running in DEMO mode")
        return
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    class_names = checkpoint.get('classes', class_names)
    base = models.resnet50(weights=None)
    in_features = base.fc.in_features
    base.fc = nn.Sequential(
        nn.Dropout(0.5), nn.Linear(in_features, 512),
        nn.ReLU(), nn.BatchNorm1d(512),
        nn.Dropout(0.3), nn.Linear(512, len(class_names))
    )
    base.load_state_dict(checkpoint['model_state'])
    base.eval()
    model = base.to(DEVICE)
    print(f"✓ Model loaded | Classes: {class_names} | Device: {DEVICE}")

load_model()

preprocess = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

def predict_image(img_path):
    if model is None:
        import random
        key = random.choice(class_names)
        probs = {c: round(random.uniform(0.02, 0.15), 4) for c in class_names}
        probs[key] = round(random.uniform(0.60, 0.95), 4)
        total = sum(probs.values())
        probs = {c: round(v/total, 4) for c,v in probs.items()}
        return key, round(probs[key]*100, 2), probs
    img = Image.open(img_path).convert("RGB")
    tensor = preprocess(img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    idx = int(probs.argmax())
    key = class_names[idx]
    all_probs = {class_names[i]: round(float(probs[i]), 4) for i in range(len(class_names))}
    return key, round(float(probs[idx])*100, 2), all_probs

# ─── DATABASE ────────────────────────────────────────────────────
def db_load():
    if DB_FILE.exists():
        with open(DB_FILE) as f:
            return json.load(f)
    return {"predictions": [], "users": [], "admins": []}

def db_save(data):
    with open(DB_FILE, 'w') as f:
        json.dump(data, f, indent=2)

def hash_pass(p):
    return hashlib.sha256(p.encode()).hexdigest()

# ─── ROUTES ──────────────────────────────────────────────────────
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/admin")
def admin_panel():
    return render_template("admin.html")

# ── AUTH APIs ──
@app.route("/api/register", methods=["POST"])
def register():
    d = request.get_json()
    db = db_load()
    # Check duplicate username
    if any(u['username'] == d['username'] for u in db['users']):
        return jsonify({"error": "Username already exists"}), 409
    user = {
        "id": uuid.uuid4().hex[:8],
        "name": d['name'],
        "username": d['username'],
        "password": hash_pass(d['password']),
        "age": d.get('age', ''),
        "gender": d.get('gender', ''),
        "email": d.get('email', ''),
        "phone": d.get('phone', ''),
        "address": d.get('address', ''),
        "created_at": datetime.now().isoformat()
    }
    db['users'].append(user)
    db_save(db)
    return jsonify({"success": True, "message": "Registered successfully!"})

@app.route("/api/login", methods=["POST"])
def login():
    d = request.get_json()
    db = db_load()
    user = next((u for u in db['users'] if u['username'] == d['username'] and u['password'] == hash_pass(d['password'])), None)
    if not user:
        return jsonify({"error": "Invalid credentials"}), 401
    # Return user data (no password)
    safe = {k: v for k, v in user.items() if k != 'password'}
    return jsonify({"success": True, "user": safe})

@app.route("/api/admin/register", methods=["POST"])
def admin_register():
    d = request.get_json()
    db = db_load()
    if any(a['username'] == d['username'] for a in db['admins']):
        return jsonify({"error": "Admin username already exists"}), 409
    admin = {
        "id": uuid.uuid4().hex[:8],
        "name": d['name'],
        "username": d['username'],
        "password": hash_pass(d['password']),
        "diseases_to_monitor": d.get('diseases', []),
        "created_at": datetime.now().isoformat()
    }
    db['admins'].append(admin)
    db_save(db)
    return jsonify({"success": True, "message": "Admin registered!"})

@app.route("/api/admin/login", methods=["POST"])
def admin_login():
    d = request.get_json()
    db = db_load()
    admin = next((a for a in db['admins'] if a['username'] == d['username'] and a['password'] == hash_pass(d['password'])), None)
    if not admin:
        return jsonify({"error": "Invalid admin credentials"}), 401
    safe = {k: v for k, v in admin.items() if k != 'password'}
    return jsonify({"success": True, "admin": safe})

# ── PREDICTION ──
@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image provided"}), 400
    file = request.files["image"]
    if not file.filename:
        return jsonify({"error": "Empty filename"}), 400

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTS:
        return jsonify({"error": f"Unsupported format: {ext}"}), 415

    uid = uuid.uuid4().hex[:10]
    filename = f"{uid}{ext}"
    save_path = UPLOAD_FOLDER / filename
    file.save(save_path)

    patient_username = request.form.get("username", "guest")

    try:
        t0 = time.time()
        class_key, confidence, all_probs = predict_image(str(save_path))
        elapsed = round((time.time() - t0)*1000, 1)
        info = CLASS_INFO[class_key]

        sorted_probs = sorted(
            [{"class_key": k, "label": CLASS_INFO[k]["label"], "probability": v} for k, v in all_probs.items()],
            key=lambda x: x["probability"], reverse=True
        )

        record = {
            "id": uid,
            "filename": filename,
            "username": patient_username,
            "class_key": class_key,
            "label": info["label"],
            "status": info["status"],
            "confidence": confidence,
            "timestamp": datetime.now().isoformat(),
            "elapsed_ms": elapsed
        }

        db = db_load()
        db['predictions'].insert(0, record)
        db_save(db)

        return jsonify({
            "success": True,
            "prediction": class_key,
            "label": info["label"],
            "status": info["status"],
            "icon": info["icon"],
            "color": info["color"],
            "confidence": confidence,
            "description": info["description"],
            "precautions": info["precautions"],
            "foods": info.get("foods", []),
            "medicine": info.get("medicine", ""),
            "all_probs": sorted_probs,
            "elapsed_ms": elapsed,
            "image_url": f"/uploads/{filename}",
            "record_id": uid
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ── STATS ──
@app.route("/stats")
def stats():
    db = db_load()
    results = db.get("predictions", [])
    total = len(results)
    normal_count = len([r for r in results if r.get("status") == 'HEALTHY'])
    abnormal_count = total - normal_count
    class_counts = {k: 0 for k in CLASS_INFO}
    for r in results:
        k = r.get("class_key", "")
        if k in class_counts:
            class_counts[k] += 1
    return jsonify({"total": total, "abnormal": abnormal_count, "normal": normal_count, "class_counts": class_counts})

# ── ADMIN: Get all results for a specific user ──
@app.route("/api/admin/user_results")
def admin_user_results():
    username = request.args.get("username", "")
    db = db_load()
    results = [r for r in db['predictions'] if r.get('username') == username]
    return jsonify(results)

# ── ADMIN: Get list of all users ──
@app.route("/api/admin/users")
def admin_users():
    db = db_load()
    users = [{k: v for k, v in u.items() if k != 'password'} for u in db['users']]
    return jsonify(users)

@app.route("/uploads/<filename>")
def uploaded_file(filename):
    return send_from_directory(UPLOAD_FOLDER, filename)

@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  RetinalAI — Advanced Eye Disease System")
    print("  http://127.0.0.1:5000")
    print("="*50 + "\n")
    app.run(debug=True, port=5000)
