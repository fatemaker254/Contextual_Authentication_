from flask import Flask, render_template, request, jsonify
import numpy as np
import pickle
import os
from analytics_routes import analytics_bp

app = Flask(__name__)
app.register_blueprint(analytics_bp)
# ─────────────────────────────────────────
# MODEL LOADERS  (lazy, with fallback)
# ─────────────────────────────────────────

def load_individual_models():
    path = os.path.join(os.path.dirname(__file__), "../Distinct_Sentence_Version", "models.pkl")
    if not os.path.exists(path):
        return None, "models.pkl not found in Distinct_Sentence_Version/"
    with open(path, "rb") as f:
        return pickle.load(f), None

def load_combined_model():
    path = os.path.join(os.path.dirname(__file__), "../External_Dataset_Version", "combined.pkl")
    if not os.path.exists(path):
        return None, None, None, "combined.pkl not found in External_Dataset_Version/"
    with open(path, "rb") as f:
        model, scaler, le = pickle.load(f)
    return model, scaler, le, None

def load_dynamic_model():
    path = os.path.join(os.path.dirname(__file__), "../Dynamic_Dataset", "combined.pkl")
    if not os.path.exists(path):
        return None, None, None, "combined.pkl not found in Dynamic_Dataset/"
    with open(path, "rb") as f:
        model, scaler, le = pickle.load(f)
    return model, scaler, le, None


# ─────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────

def extract_individual(events, text):
    """Full statistical feature set for individual models (Mode 1)."""
    down = [t for e, t in events if e == "Down"]
    up   = [t for e, t in events if e == "Up"]

    if len(down) < 5:
        return None

    H  = [up[i] - down[i]     for i in range(min(len(down), len(up)))]
    DD = [down[i] - down[i-1] for i in range(1, len(down))]
    UD = [down[i] - up[i-1]   for i in range(1, min(len(up), len(down)))]

    duration = down[-1] - down[0]
    speed    = len(text) / (duration / 1000 + 1e-5)

    def stats(x):
        return [np.mean(x), np.std(x), np.median(x),
                np.min(x),  np.max(x),
                np.percentile(x, 25), np.percentile(x, 75)]

    digraphs = {}
    for i in range(len(down) - 1):
        pair = (text[i], text[i+1]) if i + 1 < len(text) else None
        if pair is None:
            continue
        digraphs.setdefault(pair, []).append(down[i+1] - down[i])

    digraph_features = [np.mean(v) for v in list(digraphs.values())[:20]]
    while len(digraph_features) < 20:
        digraph_features.append(0)

    return stats(H) + stats(UD) + stats(DD) + [duration, speed] + digraph_features


def extract_31(timings):
    """31-feature vector for combined models (Modes 2 & 3)."""
    if len(timings) < 11:
        return None
    feats = []
    for i in range(10):
        feats.append(timings[i]["up"]   - timings[i]["down"])
        feats.append(timings[i+1]["down"] - timings[i]["down"])
        feats.append(timings[i+1]["down"] - timings[i]["up"])
    feats.append(timings[10]["up"] - timings[10]["down"])
    return np.array(feats).reshape(1, -1)

def save_and_update_dataset(user, timings):
    import csv, time as t_mod, pandas as pd

    base     = os.path.dirname(os.path.abspath(__file__))
    dyn_dir  = os.path.join(base, "..", "Dynamic_Dataset")
    auth_ks  = os.path.join(dyn_dir, "auth_keystrokes.csv")
    main_csv = os.path.join(dyn_dir, "keystroke_extracted.csv")

    os.makedirs(dyn_dir, exist_ok=True)

    # 1. Write raw keystrokes (temp)
    session_id = int(t_mod.time())
    rows = []
    for item in timings:
        rows.append([user, session_id, 0, "Down", int(item["down"] * 1000)])
        rows.append([user, session_id, 0, "Up",   int(item["up"]   * 1000)])
    with open(auth_ks, "a", newline="") as f:
        csv.writer(f).writerows(rows)

    # 2. Need at least 11 keystrokes
    if len(timings) < 11:
        raise ValueError(f"Need 11 keystrokes, got {len(timings)}")

    # 3. Load main dataset to get exact column structure
    if not os.path.exists(main_csv):
        raise FileNotFoundError(f"keystroke_extracted.csv not found at {main_csv}")

    df_main = pd.read_csv(main_csv)
    all_cols = list(df_main.columns)

    # 4. Build the CMU-style feature values from timings
    #    Each timing = {'down': float (sec), 'up': float (sec)}
    #
    #    For each consecutive key pair i → i+1:
    #      H   (Hold)      = up[i] - down[i]
    #      DD  (Down-Down) = down[i+1] - down[i]
    #      UD  (Up-Down)   = down[i+1] - up[i]
    #    Last key:
    #      H.Return        = up[10] - down[10]

    feature_values = []
    for i in range(10):
        H  = timings[i]["up"]   - timings[i]["down"]
        DD = timings[i+1]["down"] - timings[i]["down"]
        UD = timings[i+1]["down"] - timings[i]["up"]
        feature_values.extend([H, DD, UD])
    # 31st: Hold of the 11th key
    feature_values.append(timings[10]["up"] - timings[10]["down"])

    # 5. Match feature values to CMU column names by position
    #    Columns 0,1,2 = subject, sessionIndex, rep → fill with metadata
    #    Columns 3..33 = the 31 H/DD/UD features
    #    No 'user' column in CMU format — subject holds the username

    new_row = {col: None for col in all_cols}

    # Fill metadata
    if "subject"      in new_row: new_row["subject"]      = user
    if "sessionIndex" in new_row: new_row["sessionIndex"] = session_id
    if "rep"          in new_row: new_row["rep"]          = 1

    # Fill the 31 feature columns (cols index 3 to 33)
    feature_cols = all_cols[3:34]   # exactly 31 columns after subject/sessionIndex/rep
    for col, val in zip(feature_cols, feature_values):
        new_row[col] = round(val, 6)

    # 6. Append and save
    df_new = pd.DataFrame([new_row], columns=all_cols)
    df_out = pd.concat([df_main, df_new], ignore_index=True)
    df_out.to_csv(main_csv, index=False)

    print(f"[OK] Appended row for '{user}' — total rows: {len(df_out)}")

    # 7. Clear temp file
    open(auth_ks, "w").close()

# ─────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/users/<int:mode>")
def get_users(mode):
    """Return known users for a given mode (2 & 3 only)."""
    if mode == 1:
        models, err = load_individual_models()
        if err:
            return jsonify({"users": [], "error": err})
        return jsonify({"users": list(models.keys())})
    elif mode == 2:
        _, _, le, err = load_combined_model()
        if err:
            return jsonify({"users": [], "error": err})
        return jsonify({"users": list(le.classes_)})
    elif mode == 3:
        _, _, le, err = load_dynamic_model()
        if err:
            return jsonify({"users": [], "error": err})
        return jsonify({"users": list(le.classes_)})
    return jsonify({"users": [], "error": "Invalid mode"})


@app.route("/api/authenticate", methods=["POST"])
def authenticate():
    data      = request.json
    mode      = int(data.get("mode", 1))
    user      = data.get("user", "").strip()
    threshold = float(data.get("threshold", 70))
    events    = data.get("events", [])    # [{type, time}]
    text      = data.get("text", "")
    timings   = data.get("timings", [])   # [{down, up}]

    # ── MODE 1: Individual User Model ──────────────────────────
    if mode == 1:
        models, err = load_individual_models()
        if err:
            return jsonify({"error": err}), 500

        if user not in models:
            return jsonify({"error": f"User '{user}' not found in model"}), 400

        # Convert threshold from 0-100 → 0-1
        thresh = threshold / 100.0

        event_list = [(e["type"], e["time"]) for e in events]
        feat = extract_individual(event_list, text)
        if feat is None:
            return jsonify({"error": "Not enough keystrokes (need ≥ 5)"}), 400

        X = np.array(feat).reshape(1, -1)
        m = models[user]
        score = m["model"].predict_proba(m["scaler"].transform(X))[0][1]

        return jsonify({
            "score":     round(float(score) * 100, 2),
            "threshold": round(thresh * 100, 2),
            "granted":   bool(score > thresh),
            "user":      user,
            "mode":      1
        })

    # ── MODE 2: Combined Model Basic ───────────────────────────
    elif mode == 2:
        model, scaler, le, err = load_combined_model()
        if err:
            return jsonify({"error": err}), 500

        if user not in list(le.classes_):
            return jsonify({"error": f"User '{user}' not in known users"}), 400

        feat = extract_31(timings)
        if feat is None:
            return jsonify({"error": f"Need ≥ 11 keystrokes, got {len(timings)}"}), 400

        feat_scaled = scaler.transform(feat)
        probs       = model.predict_proba(feat_scaled)[0]

        pred_idx       = int(np.argmax(probs))
        predicted_user = le.inverse_transform([pred_idx])[0]
        predicted_conf = float(probs[pred_idx]) * 100

        claim_idx  = list(le.classes_).index(user)
        claim_conf = float(probs[claim_idx]) * 100

        sorted_idx  = np.argsort(probs)[::-1]
        second_idx  = sorted_idx[1]
        second_user = le.inverse_transform([second_idx])[0]
        second_conf = float(probs[second_idx]) * 100

        granted = claim_conf >= threshold and predicted_user == user

        return jsonify({
            "score":          round(claim_conf, 2),
            "threshold":      threshold,
            "granted":        granted,
            "user":           user,
            "predicted_user": predicted_user,
            "predicted_conf": round(predicted_conf, 2),
            "second_user":    second_user,
            "second_conf":    round(second_conf, 2),
            "mode":           2
        })

    # ── MODE 3: Combined + Dynamic Dataset Update ───────────────
    elif mode == 3:
        model, scaler, le, err = load_dynamic_model()
        if err:
            return jsonify({"error": err}), 500

        if user not in list(le.classes_):
            return jsonify({"error": f"User '{user}' not in known users"}), 400

        feat = extract_31(timings)
        if feat is None:
            return jsonify({"error": f"Need ≥ 11 keystrokes, got {len(timings)}"}), 400

        feat_scaled = scaler.transform(feat)
        probs       = model.predict_proba(feat_scaled)[0]

        pred_idx       = int(np.argmax(probs))
        predicted_user = le.inverse_transform([pred_idx])[0]
        predicted_conf = float(probs[pred_idx]) * 100

        claim_idx  = list(le.classes_).index(user)
        claim_conf = float(probs[claim_idx]) * 100

        sorted_idx  = np.argsort(probs)[::-1]
        second_idx  = sorted_idx[1]
        second_user = le.inverse_transform([second_idx])[0]
        second_conf = float(probs[second_idx]) * 100

        granted = claim_conf >= threshold and predicted_user == user

        if granted:
            try:
                save_and_update_dataset(user, timings)
                dataset_updated = True
            except Exception as e:
                dataset_updated = False
        else:
            dataset_updated = False

        return jsonify({
            "score":           round(claim_conf, 2),
            "threshold":       threshold,
            "granted":         granted,
            "user":            user,
            "predicted_user":  predicted_user,
            "predicted_conf":  round(predicted_conf, 2),
            "second_user":     second_user,
            "second_conf":     round(second_conf, 2),
            "dataset_updated": dataset_updated,
            "mode":            3
        })

    return jsonify({"error": "Invalid mode"}), 400


if __name__ == "__main__":
    app.run(debug=True, port=5000)
