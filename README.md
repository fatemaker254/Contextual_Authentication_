# KeyStroke Auth — Flask Web Frontend

## Folder Structure

```
keystroke_auth/
│
├── app.py                          ← Flask backend (main entry point)
├── requirements.txt
│
├── Distinct_Sentence_Version/
│   ├── authenticate.py             ← your original file (unchanged)
│   └── models.pkl                  ← ⚠ PLACE YOUR FILE HERE
│
├── External_Dataset_Version/
│   ├── authenticate.py             ← your original file (unchanged)
│   └── combined.pkl                ← ⚠ PLACE YOUR FILE HERE
│
├── Dynamic_Dataset/
│   ├── authenticate.py             ← your original file (unchanged)
│   ├── combined.pkl                ← ⚠ PLACE YOUR FILE HERE
│   ├── keystroke_extracted.csv     ← ⚠ PLACE YOUR FILE HERE
│   ├── auth_keystrokes.csv         ← auto-created on first auth
│   └── auth_features.csv           ← auto-created on first auth
│
├── templates/
│   └── index.html
│
└── static/
    ├── css/style.css
    └── js/main.js
```

## Setup

```bash
pip install -r requirements.txt
python app.py
```

Then open http://localhost:5000 in your browser.

## How it works

### Step 1 — Choose Mode
| Mode | Description |
|------|-------------|
| 1 — Individual | Loads `Distinct_Sentence_Version/models.pkl`. Type any sentence. |
| 2 — Combined   | Loads `External_Dataset_Version/combined.pkl`. Needs ≥11 keystrokes. |
| 3 — Dynamic    | Loads `Dynamic_Dataset/combined.pkl`. On success, appends to dataset. |

### Step 2 — Configure
- Enter/select your username
- Set confidence threshold with the slider (0–100%)

### Step 3 — Type
- Click the typing box and type your sentence
- Press **ENTER** when done
- The live waveform shows your keystroke rhythm
- Click **ANALYZE** to authenticate

### Step 4 — Result
- See your confidence score, best match, and authentication decision
- For Mode 3, the dataset is updated automatically on success

## Notes
- The frontend captures keystroke timing **entirely in the browser** using `keydown`/`keyup` events — no `pynput` needed.
- Feature extraction mirrors your Python code exactly (statistical features for Mode 1, 31-feature vector for Modes 2 & 3).
- All model files must be placed in the correct subfolders before running.
