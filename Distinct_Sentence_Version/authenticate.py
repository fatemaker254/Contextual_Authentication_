import pickle
import numpy as np
import time
import pandas as pd
from pynput import keyboard

with open("models.pkl","rb") as f:
    models = pickle.load(f)

class Session:
    def __init__(self):
        self.events=[]
        self.text=""

    def on_press(self,key):
        try:
            print(key.char,end="",flush=True)
            self.text+=key.char
        except:
            if key==keyboard.Key.space:
                print(" ",end="",flush=True)
                self.text+=" "
            elif key==keyboard.Key.enter:
                print()
                return False
            elif key==keyboard.Key.backspace:
                self.text=self.text[:-1]
                print("\b \b",end="",flush=True)
            else:
                return
        self.events.append(("Down",int(time.time()*1000)))

    def on_release(self,key):
        self.events.append(("Up",int(time.time()*1000)))

def extract(events, text):

    down = [t for e, t in events if e == "Down"]
    up = [t for e, t in events if e == "Up"]

    if len(down) < 5:
        return None

    H = [up[i] - down[i] for i in range(min(len(down), len(up)))]
    DD = [down[i] - down[i-1] for i in range(1, len(down))]
    UD = [down[i] - up[i-1] for i in range(1, min(len(up), len(down)))]

    duration = down[-1] - down[0]
    speed = len(text) / (duration/1000 + 1e-5)

    def stats(x):
        return [
            np.mean(x), np.std(x), np.median(x),
            np.min(x), np.max(x),
            np.percentile(x,25), np.percentile(x,75)
        ]

    # 🔥 DIGRAPH FEATURES (same as training)
    digraphs = {}
    for i in range(len(down) - 1):
        pair = (text[i], text[i+1]) if i+1 < len(text) else None

        if pair is None:
            continue

        time_diff = down[i+1] - down[i]

        if pair not in digraphs:
            digraphs[pair] = []

        digraphs[pair].append(time_diff)

    digraph_features = []

    for pair in list(digraphs.keys())[:20]:
        digraph_features.append(np.mean(digraphs[pair]))

    # ⚠️ IMPORTANT: pad to fixed length (20)
    while len(digraph_features) < 20:
        digraph_features.append(0)

    return (
        stats(H) +
        stats(UD) +
        stats(DD) +
        [duration, speed] +
        digraph_features
    )

def authenticate(user):

    if user not in models:
        print("User not found")
        return

    threshold=float(input("Threshold (0-1): ") or 0.7)

    s=Session()
    print("\nType ANY sentence and press ENTER:")
    with keyboard.Listener(on_press=s.on_press,on_release=s.on_release) as l:
        l.join()

    feat=extract(s.events,s.text)
    if not feat:
        print("Not enough data")
        return

    X=np.array(feat).reshape(1,-1)

    m=models[user]
    score=m["model"].predict_proba(m["scaler"].transform(X))[0][1]

    print(f"\nScore: {score:.3f}")

    if score>threshold:
        print("✅ ACCEPTED")
    else:
        print("❌ REJECTED")

if __name__=="__main__":
    u=input("Enter username: ")
    authenticate(u)