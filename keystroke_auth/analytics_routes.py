"""
analytics_routes.py

Add to app.py:
    from analytics_routes import analytics_bp
    app.register_blueprint(analytics_bp)
"""

import os, pickle, traceback
import numpy as np
import pandas as pd
from flask import Blueprint, jsonify, render_template_string
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_curve,
)
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold

analytics_bp = Blueprint("analytics", __name__)

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(BASE, ".."))


# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────

def _find(folder, *names):
    for name in names:
        p = os.path.join(ROOT, folder, name)
        if os.path.exists(p):
            return p
    return None


def _read(path):
    if path is None:
        return None
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".xls", ".xlsx"):
            return pd.read_excel(path)
        try:
            return pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            return pd.read_csv(path, encoding="latin-1")
    except Exception:
        traceback.print_exc()
        return None


def _load_pkl(folder, *names):
    for name in names:
        p = os.path.join(ROOT, folder, name)
        if os.path.exists(p):
            with open(p, "rb") as f:
                return pickle.load(f)
    return None


def _safe(fn):
    try:
        return fn()
    except Exception as e:
        traceback.print_exc()
        return {"error": str(e)}


# ─────────────────────────────────────────────────────────────
# MODE 1 — Distinct_Sentence_Version
# features.csv has NO header — col 0 = username, rest = features
# Pass .values to scaler to bypass sklearn column-name check
# ─────────────────────────────────────────────────────────────

def compute_mode1():
    FOLDER = "Distinct_Sentence_Version"

    models = _load_pkl(FOLDER, "models.pkl")
    if models is None:
        return {"error": "models.pkl not found in Distinct_Sentence_Version/"}

    feat_path = _find(FOLDER,
                      "features.csv", "features.xls", "features.xlsx")
    if feat_path is None:
        return {"error": "features file not found in Distinct_Sentence_Version/"}

    # Read WITHOUT header — col 0 is username, rest are numeric features
    ext = os.path.splitext(feat_path)[1].lower()
    if ext in (".xls", ".xlsx"):
        df = pd.read_excel(feat_path, header=None)
    else:
        try:
            df = pd.read_csv(feat_path, header=None, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(feat_path, header=None, encoding="latin-1")

    if df is None or df.empty:
        return {"error": "features file is empty or unreadable"}

    # Col 0 = user label, rest = features
    user_col  = 0
    # Strip trailing/leading whitespace from user column
    df[user_col] = df[user_col].astype(str).str.strip()
    # Drop header artifact rows where col0 is purely numeric (e.g. "0")
    df = df[~df[user_col].str.match(r"^\d+$")].reset_index(drop=True)
    feat_cols = list(range(1, df.shape[1]))

    per_user   = []
    all_acc    = []
    all_true   = []
    all_pred   = []
    all_scores = []

    for user in df[user_col].unique():
        if user not in models:
            continue

        user_data  = df[df[user_col] == user]
        other_data = df[df[user_col] != user]

        if len(user_data) == 0 or len(other_data) == 0:
            continue

        combined = pd.concat([user_data, other_data])
        # ── KEY FIX: use .values so sklearn skips column-name validation ──
        X_test = combined[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0).values
        y_true = np.array([1] * len(user_data) + [0] * len(other_data))

        m = models[user]

        try:
            X_scaled = m["scaler"].transform(X_test)
        except Exception as e:
            continue   # skip user if still fails

        y_pred  = m["model"].predict(X_scaled)
        y_proba = m["model"].predict_proba(X_scaled)[:, 1]

        acc  = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, zero_division=0)
        rec  = recall_score(y_true, y_pred, zero_division=0)
        f1   = f1_score(y_true, y_pred, zero_division=0)

        try:
            # Balanced EER: sample equal genuine/imposter for fair calculation
            genuine_scores  = y_proba[y_true == 1]
            imposter_scores = y_proba[y_true == 0]
            n_bal = min(len(genuine_scores), len(imposter_scores))
            if n_bal < 2:
                eer = 0.0
            else:
                rng = np.random.default_rng(42)
                g_samp = rng.choice(genuine_scores,  n_bal, replace=False)
                i_samp = rng.choice(imposter_scores, n_bal, replace=False)
                bal_scores = np.concatenate([g_samp, i_samp])
                bal_labels = np.array([1]*n_bal + [0]*n_bal)
                fpr, tpr, _ = roc_curve(bal_labels, bal_scores)
                fnr = 1 - tpr
                idx = np.argmin(np.abs(fpr - fnr))
                eer = float(np.mean([fpr[idx], fnr[idx]])) * 100
        except Exception:
            eer = 0.0

        per_user.append({
            "user":      str(user),
            "accuracy":  round(acc  * 100, 2),
            "precision": round(prec * 100, 2),
            "recall":    round(rec  * 100, 2),
            "f1":        round(f1   * 100, 2),
            "eer":       round(eer,  2),
        })

        all_acc.append(acc)
        all_true.extend(y_true.tolist())
        all_pred.extend(y_pred.tolist())
        all_scores.extend(y_proba.tolist())

    if not per_user:
        return {"error": "No valid users found — check that usernames in features.csv match models.pkl keys"}

    # Aggregate feature importances across all user models
    n_feats      = len(feat_cols)
    feat_imp_agg = np.zeros(n_feats)
    count        = 0
    for bundle in models.values():
        try:
            imp = bundle["model"].feature_importances_
            if len(imp) == n_feats:
                feat_imp_agg += imp
                count += 1
        except Exception:
            pass
    if count:
        feat_imp_agg /= count

    top_idx = np.argsort(feat_imp_agg)[::-1][:12]
    feature_importance = [
        {"feature": f"feat_{feat_cols[i]}", "importance": round(float(feat_imp_agg[i]) * 100, 2)}
        for i in top_idx
    ]

    # FAR / FRR sweep
    all_true_arr  = np.array(all_true)
    all_score_arr = np.array(all_scores)
    threshold_sweep = []
    for t in range(40, 101, 3):
        thresh = t / 100.0
        pred   = (all_score_arr >= thresh).astype(int)
        fp = int(np.sum((pred == 1) & (all_true_arr == 0)))
        fn = int(np.sum((pred == 0) & (all_true_arr == 1)))
        tn = int(np.sum((pred == 0) & (all_true_arr == 0)))
        tp = int(np.sum((pred == 1) & (all_true_arr == 1)))
        threshold_sweep.append({
            "threshold": t,
            "FAR": round(fp / max(fp + tn, 1) * 100, 2),
            "FRR": round(fn / max(fn + tp, 1) * 100, 2),
        })

    return {
        "overall": {
            "accuracy":  round(float(np.mean(all_acc)) * 100, 2),
            "precision": round(precision_score(all_true, all_pred, zero_division=0) * 100, 2),
            "recall":    round(recall_score(all_true, all_pred, zero_division=0) * 100, 2),
            "f1":        round(f1_score(all_true, all_pred, zero_division=0) * 100, 2),
        },
        "per_user":           per_user,
        "feature_importance": feature_importance,
        "threshold_sweep":    threshold_sweep,
    }


# ─────────────────────────────────────────────────────────────
# MODE 2 & 3 — multi-class RF
# Uses saved combined.pkl (model, scaler, le)
# Passes .values to bypass sklearn column-name check
# ─────────────────────────────────────────────────────────────

def compute_mode_combined(folder, csv_candidates):
    model_obj = _load_pkl(folder, "combined.pkl")
    if model_obj is None:
        return {"error": f"combined.pkl not found in {folder}/"}

    model, scaler, le = model_obj

    dataset_path = _find(folder, *csv_candidates)
    if dataset_path is None:
        return {"error": f"Dataset not found in {folder}/. Tried: {csv_candidates}"}

    df = _read(dataset_path)
    if df is None or df.empty:
        return {"error": "Dataset file is empty or unreadable"}

    # Identify label column
    label_col = "subject" if "subject" in df.columns else df.columns[0]
    y_raw     = df[label_col].astype(str)

    # Drop metadata, keep numeric features only
    drop_cols = [c for c in ["subject", "sessionIndex", "rep"] if c in df.columns]
    X_df      = df.drop(columns=drop_cols).select_dtypes(include=[np.number]).fillna(0)

    # Keep only rows whose label is known to the model
    mask  = y_raw.isin([str(c) for c in le.classes_])
    X_df  = X_df[mask].reset_index(drop=True)
    y_raw = y_raw[mask].reset_index(drop=True)

    if len(X_df) == 0:
        return {"error": "No rows match users known to the saved model"}

    # ── KEY FIX: pass .values to skip sklearn column-name validation ──
    X_vals    = X_df.values
    y_encoded = le.transform(y_raw)

    # train/test split
    try:
        X_train, X_test, y_train, y_test = train_test_split(
            X_vals, y_encoded, test_size=0.3, random_state=42, stratify=y_encoded
        )
    except ValueError:
        X_train, X_test, y_train, y_test = train_test_split(
            X_vals, y_encoded, test_size=0.3, random_state=42
        )

    X_train_scaled = scaler.transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    y_pred   = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    users    = list(le.classes_)

    # per-class report
    report = classification_report(
        y_test, y_pred, target_names=users,
        output_dict=True, zero_division=0
    )
    per_class = [
        {
            "user":      str(u),
            "precision": round(report[u]["precision"] * 100, 2),
            "recall":    round(report[u]["recall"]    * 100, 2),
            "f1":        round(report[u]["f1-score"]  * 100, 2),
            "support":   int(report[u]["support"]),
        }
        for u in users if u in report
    ]

    # confusion matrix
    cm      = confusion_matrix(y_test, y_pred, labels=list(range(len(users))))
    cm_data = [
        {"actual": users[ri], "predicted": users[ci], "value": int(cm[ri][ci])}
        for ri in range(len(users))
        for ci in range(len(users))
    ]

    # 5-fold CV on full dataset
    X_all_scaled = scaler.transform(X_vals)
    min_class    = int(np.bincount(y_encoded).min())
    n_splits     = max(2, min(5, min_class))
    cv_scores    = cross_val_score(model, X_all_scaled, y_encoded,
                                   cv=n_splits, scoring="accuracy")
    cv_folds = [
        {"fold": f"Fold {i+1}", "accuracy": round(float(cv_scores[i]) * 100, 2)}
        for i in range(n_splits)
    ]

    # feature importances
    feat_names  = list(X_df.columns)
    importances = model.feature_importances_
    top_idx     = np.argsort(importances)[::-1][:12]
    feat_imp    = [
        {"feature": str(feat_names[i]), "importance": round(float(importances[i]) * 100, 2)}
        for i in top_idx
    ]

    samples_per_user = {str(k): int(v) for k, v in y_raw.value_counts().items()}

    return {
        "overall": {
            "accuracy":  round(accuracy * 100, 2),
            "precision": round(precision_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
            "recall":    round(recall_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
            "f1":        round(f1_score(y_test, y_pred, average="weighted", zero_division=0) * 100, 2),
            "cv_mean":   round(float(cv_scores.mean()) * 100, 2),
            "cv_std":    round(float(cv_scores.std())  * 100, 2),
        },
        "cv_folds":           cv_folds,
        "confusion_matrix":   cm_data,
        "users":              users,
        "per_class":          per_class,
        "feature_importance": feat_imp,
        "samples_per_user":   samples_per_user,
        "total_samples":      int(len(df)),
    }


# ─────────────────────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────────────────────

@analytics_bp.route("/api/analytics")
def get_analytics():
    return jsonify({
        "mode1": _safe(compute_mode1),
        "mode2": _safe(lambda: compute_mode_combined(
            "External_Dataset_Version",
            ["combinedkeystrokes.csv",   "combinedkeystrokes.xls",
             "combinedkeystrokes.xlsx",
             "keystroke_extracted.csv",  "keystroke_extracted.xls",
             "keystroke_extracted.xlsx"]
        )),
        "mode3": _safe(lambda: compute_mode_combined(
            "Dynamic_Dataset",
            ["keystroke_extracted.csv",  "keystroke_extracted.xls",
             "keystroke_extracted.xlsx"]
        )),
    })


@analytics_bp.route("/analytics")
def analytics_page():
    template_path = os.path.join(BASE, "templates", "analytics.html")
    with open(template_path, "r", encoding="utf-8") as f:
        return render_template_string(f.read())


# ─────────────────────────────────────────────────────────────
# DEBUG ROUTE — visit /api/analytics/debug to diagnose
# ─────────────────────────────────────────────────────────────

@analytics_bp.route("/api/analytics/debug")
def debug_analytics():
    FOLDER = "Distinct_Sentence_Version"
    out = {}

    # 1. Check models.pkl
    models = _load_pkl(FOLDER, "models.pkl")
    if models is None:
        return jsonify({"error": "models.pkl not found"})

    out["model_users"] = list(models.keys())
    out["model_user_count"] = len(models)

    # 2. Check features file
    feat_path = _find(FOLDER, "features.csv", "features.xls", "features.xlsx")
    out["features_file_found"] = feat_path

    if feat_path:
        ext = os.path.splitext(feat_path)[1].lower()
        if ext in (".xls", ".xlsx"):
            df = pd.read_excel(feat_path, header=None)
        else:
            try:
                df = pd.read_csv(feat_path, header=None, encoding="utf-8")
            except UnicodeDecodeError:
                df = pd.read_csv(feat_path, header=None, encoding="latin-1")

        out["features_shape"] = list(df.shape)
        out["features_col0_unique"] = [str(x) for x in df[0].unique().tolist()]
        out["features_col0_count"] = int(df[0].nunique())

        # Check which CSV users match model keys
        csv_users = df[0].unique().tolist()
        matched   = [str(u) for u in csv_users if u in models]
        unmatched = [str(u) for u in csv_users if u not in models]
        out["matched_users"]   = matched
        out["unmatched_users"] = unmatched

        # Show sample counts per user
        counts = df[0].value_counts().to_dict()
        out["samples_per_user"] = {str(k): int(v) for k, v in counts.items()}

    return jsonify(out)