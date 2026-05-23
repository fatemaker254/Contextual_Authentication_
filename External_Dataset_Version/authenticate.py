import pickle
import numpy as np
import time
from pynput import keyboard

# ==========================================
# 1. LOAD THE COMBINED MODEL
# ==========================================
MODEL_PATH = "combined.pkl"

try:
    with open(MODEL_PATH, "rb") as f:
        # Load the tuple (model, scaler, le)
        model, scaler, le = pickle.load(f)
    known_users = list(le.classes_)
    print(f"✅ Loaded model. Known users: {', '.join(known_users)}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    exit()

class AuthSession:
    def __init__(self):
        self.temp_presses = {} # To track down-times for active keys
        self.final_timings = [] # To store {down, up} pairs
        self.finished = False

    def on_press(self, key):
        # Stop recording if Enter is pressed
        if key == keyboard.Key.enter:
            self.finished = True
            return False 

        try:
            # Identify the key
            k = key.char if hasattr(key, 'char') else str(key)
            if k not in self.temp_presses:
                self.temp_presses[k] = time.time()
                print(k, end="", flush=True) # Visual feedback
        except:
            pass

    def on_release(self, key):
        try:
            k = key.char if hasattr(key, 'char') else str(key)
            if k in self.temp_presses:
                down_t = self.temp_presses.pop(k)
                up_t = time.time()
                # Record the timing pair
                self.final_timings.append({'down': down_t, 'up': up_t})
        except:
            pass

def calculate_31_features(timings):
    """ Extracts exactly 11 keys to form the 31-feature vector """
    if len(timings) < 11:
        return None
    
    feats = []
    # Loop through the first 10 keys to get H, DD, UD
    for i in range(10):
        # H (Hold): Time key was held down
        feats.append(timings[i]['up'] - timings[i]['down'])
        # DD (Down-Down): Gap between current key down and next key down
        feats.append(timings[i+1]['down'] - timings[i]['down'])
        # UD (Up-Down): Gap between current key up and next key down
        feats.append(timings[i+1]['down'] - timings[i]['up'])
    
    # 31st Feature: Hold of the 11th key
    feats.append(timings[10]['up'] - timings[10]['down'])
    
    return np.array(feats).reshape(1, -1)

# ==========================================
# 2. RUN AUTHENTICATION
# ==========================================
def run_auth():
    print("\n--- BIOMETRIC IDENTITY VERIFICATION ---")
    
    # 1. Claim identity
    claim = input(f"Claim your identity ({'/'.join(known_users)}): ").strip()
    if claim not in known_users:
        print(f"❌ '{claim}' is not a known user.")
        return

    # 2. Set threshold manually
    try:
        threshold = float(input("Enter confidence threshold (0–100): "))
    except:
        print("❌ Invalid threshold. Using default = 70%")
        threshold = 70.0

    # 3. Start recording
    print(f"\nHello {claim}. Type your sentence and press ENTER to authenticate:")
    print("Type here: ", end="", flush=True)
    
    session = AuthSession()
    with keyboard.Listener(on_press=session.on_press, on_release=session.on_release) as listener:
        listener.join()

    # 4. Analyze Data
    print("\n\nAnalyzing typing pattern...")
    
    feat_vector = calculate_31_features(session.final_timings)
    
    if feat_vector is None:
        print(f"❌ Error: You typed {len(session.final_timings)} keys. Need at least 11.")
        return

    # Scale
    feat_scaled = scaler.transform(feat_vector)

    # Predict probabilities
    probs = model.predict_proba(feat_scaled)[0]

    # Get predicted user
    pred_idx = np.argmax(probs)
    predicted_user = le.inverse_transform([pred_idx])[0]
    predicted_conf = probs[pred_idx] * 100

    # Get claimed user's probability
    claim_idx = list(le.classes_).index(claim)
    claim_conf = probs[claim_idx] * 100

    # Get second best (for comparison)
    sorted_idx = np.argsort(probs)[::-1]
    second_idx = sorted_idx[1]
    second_user = le.inverse_transform([second_idx])[0]
    second_conf = probs[second_idx] * 100

    # =====================================
    # DECISION LOGIC
    # =====================================
    print("="*50)

    print(f"🔍 Claimed User Confidence: {claim_conf:.2f}%")
    print(f"🏆 Best Match: {predicted_user} ({predicted_conf:.2f}%)")
    print(f"🥈 Second Closest: {second_user} ({second_conf:.2f}%)")

    # Decision
    if claim_conf >= threshold and predicted_user == claim:
        print("\n✅ ACCESS GRANTED")
        print(f"Authenticated as: {claim.upper()}")
        print(f"Confidence: {claim_conf:.2f}%")

    else:
        print("\n🚫 ACCESS DENIED")

        if predicted_user != claim:
            print(f"❗ You are closer to: {predicted_user}")
        else:
            print(f"❗ Confidence too low (< {threshold}%)")

        print(f"Your score: {claim_conf:.2f}%")

    print("="*50 + "\n")

if __name__ == "__main__":
    run_auth()