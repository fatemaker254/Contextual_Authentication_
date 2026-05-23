import pickle
import numpy as np
import time
import csv
import pandas as pd
from pynput import keyboard
from feature_extractor import extract_features_general

MODEL_PATH = "combined.pkl"

with open(MODEL_PATH, "rb") as f:
    model, scaler, le = pickle.load(f)

known_users = list(le.classes_)


# -------------------------------
# SESSION CLASS
# -------------------------------
class AuthSession:
    def __init__(self):
        self.temp_presses = {}
        self.final_timings = []
        self.finished = False

    def on_press(self, key):
        if key == keyboard.Key.enter:
            return False

        try:
            k = key.char if hasattr(key, 'char') else str(key)
            if k not in self.temp_presses:
                self.temp_presses[k] = time.time()
                print(k, end="", flush=True)
        except:
            pass

    def on_release(self, key):
        try:
            k = key.char if hasattr(key, 'char') else str(key)
            if k in self.temp_presses:
                down_t = self.temp_presses.pop(k)
                up_t = time.time()
                self.final_timings.append({'down': down_t, 'up': up_t})
        except:
            pass


# -------------------------------
# FEATURE EXTRACTION (31)
# -------------------------------
def calculate_31_features(timings):
    if len(timings) < 11:
        return None

    feats = []
    for i in range(10):
        feats.append(timings[i]['up'] - timings[i]['down'])
        feats.append(timings[i+1]['down'] - timings[i]['down'])
        feats.append(timings[i+1]['down'] - timings[i]['up'])

    feats.append(timings[10]['up'] - timings[10]['down'])
    return np.array(feats).reshape(1, -1)


# -------------------------------
# SAVE AUTH DATA
# -------------------------------
def save_auth_data(user, timings):
    filename = "auth_keystrokes.csv"
    session_id = int(time.time())

    rows = []
    for t in timings:
        rows.append([user, session_id, 0, "Down", int(t['down'] * 1000)])
        rows.append([user, session_id, 0, "Up", int(t['up'] * 1000)])

    with open(filename, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(rows)


# -------------------------------
# APPEND TO DATASET
# -------------------------------
def append_dataset():
    main = "keystroke_extracted.csv"
    new = "auth_features.csv"

    df_main = pd.read_csv(main)
    df_new = pd.read_csv(new)

    df = pd.concat([df_main, df_new], ignore_index=True)
    df.to_csv(main, index=False)


# -------------------------------
# AUTHENTICATION
# -------------------------------
def run_auth():
    print("\n--- AUTHENTICATION ---")

    claim = input(f"User ({'/'.join(known_users)}): ").strip()

    if claim not in known_users:
        print("Unknown user")
        return

    threshold = float(input("Threshold (0-100): "))

    print("Type sentence:")
    session = AuthSession()

    with keyboard.Listener(
        on_press=session.on_press,
        on_release=session.on_release
    ) as listener:
        listener.join()

    feat = calculate_31_features(session.final_timings)

    if feat is None:
        print("Not enough keystrokes")
        return

    feat_scaled = scaler.transform(feat)
    probs = model.predict_proba(feat_scaled)[0]

    pred_idx = np.argmax(probs)
    predicted_user = le.inverse_transform([pred_idx])[0]

    claim_idx = list(le.classes_).index(claim)
    claim_conf = probs[claim_idx] * 100

    print(f"\nConfidence: {claim_conf:.2f}%")
    print(f"Predicted: {predicted_user}")

    # -------------------------------
    # SUCCESS → DYNAMIC UPDATE
    # -------------------------------
    if claim_conf >= threshold and predicted_user == claim:

        print("ACCESS GRANTED")
        print("Updating dataset...")

        save_auth_data(claim, session.final_timings)

        extract_features_general("auth_keystrokes.csv", "auth_features.csv")

        append_dataset()

        print("Dataset updated successfully")


    else:
        print("ACCESS DENIED")
        
    open("auth_keystrokes.csv", "w").close()
    open("auth_features.csv", "w").close()

if __name__ == "__main__":
    run_auth()