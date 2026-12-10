"""
AMPERE - modul AI

  1. Isolation Forest : deteksi anomali pada pembacaan PZEM
                        (voltage, current, power, frequency, power_factor)
  2. LSTM (PyTorch)   : prediksi daya (W) untuk HORIZON langkah ke depan

File ini hanya berisi logika model (tanpa FastAPI). Letakkan di folder yang
sama dengan main.py. Model disimpan per perangkat di folder MODEL_DIR.

Library (di-import saat dibutuhkan, jadi backend tetap bisa start tanpa
library AI):
    pip install numpy scikit-learn joblib torch
"""

import copy
import os
import re
import threading
from datetime import datetime, timezone

import numpy as np

# ============================================================
# KONFIGURASI
# ============================================================

MODEL_DIR = os.getenv("AI_MODEL_DIR", "models")

# Model dianggap usang setelah sekian jam (hanya ditandai, tidak dilatih ulang otomatis)
MAX_MODEL_AGE_SECONDS = int(os.getenv("AI_MODEL_MAX_AGE_HOURS", "24")) * 3600

SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

# Fitur Isolation Forest. Energi tidak dipakai karena nilainya kumulatif.
FEATURES = ["voltage", "current", "power", "frequency", "power_factor"]

# Batas bawah skala untuk penjelasan "fitur mana yang menyimpang" (z-score)
FEATURE_MIN_SCALE = np.array([1.0, 0.01, 1.0, 0.1, 0.02])

# Batas fisik PZEM-004T 100A. Data di luar batas = rusak/glitch.
LIMITS = {
    "voltage": (0.0, 300.0),
    "current": (0.0, 100.0),
    "power": (0.0, 23000.0),
    "frequency": (0.0, 70.0),
    "power_factor": (0.0, 1.0),
}

# LSTM
WINDOW = 30        # jumlah pembacaan masa lalu yang dilihat model
HORIZON = 12       # jumlah pembacaan ke depan yang diprediksi (12 x 5 detik = 1 menit)
GAP_SECONDS = 60   # jeda lebih dari ini dianggap perangkat putus (urutan dipotong)

MIN_ROWS_IFOREST = 100
MIN_WINDOWS_LSTM = 60

# Arus minimal (A) agar beban dianggap menyala. Dipakai untuk membandingkan
# pembacaan dengan kondisi yang sama (ON dengan ON, OFF dengan OFF).
LOAD_ON_A = 0.02


class NotEnoughData(Exception):
    def __init__(self, model, have, need, unit="baris data"):
        self.model = model
        self.have = have
        self.need = need
        super().__init__(
            f"Data belum cukup untuk melatih {model}: {have} {unit} "
            f"(minimal {need})."
        )


# ============================================================
# UTILITAS DATA
# ============================================================

def _num(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def to_datetime(value):
    if isinstance(value, datetime):
        dt = value
    else:
        dt = datetime.fromisoformat(str(value))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def is_valid_row(row):
    """True jika semua fitur berupa angka dan berada dalam batas fisik PZEM."""
    if row.get("time") is None:
        return False

    for name in FEATURES:
        v = _num(row.get(name))
        if v is None:
            return False
        lo, hi = LIMITS[name]
        if not lo <= v <= hi:
            return False

    return True


def clean_rows(rows):
    return [r for r in rows if is_valid_row(r)]


def feature_matrix(rows):
    return np.array(
        [[float(r[name]) for name in FEATURES] for r in rows], dtype=float
    )


def segments(rows):
    """Pecah deret waktu di setiap jeda > GAP_SECONDS (perangkat sempat offline)."""
    result, current, prev = [], [], None

    for r in rows:
        t = to_datetime(r["time"])

        if prev is not None and (t - prev).total_seconds() > GAP_SECONDS:
            if current:
                result.append(current)
            current = []

        current.append(r)
        prev = t

    if current:
        result.append(current)

    return result


# ============================================================
# CACHE, LOCK, PENYIMPANAN
# ============================================================

_cache = {"iforest": {}, "lstm": {}}
_locks = {}
_locks_guard = threading.Lock()


def check_device_id(device_id):
    if not SAFE_ID.match(device_id):
        raise ValueError("device_id tidak valid")


def device_lock(device_id, kind):
    """Satu lock per (perangkat, jenis model) supaya pelatihan tidak bentrok."""
    with _locks_guard:
        return _locks.setdefault((device_id, kind), threading.Lock())


def _path(device_id, kind, ext):
    check_device_id(device_id)
    os.makedirs(MODEL_DIR, exist_ok=True)
    return os.path.join(MODEL_DIR, f"{device_id}_{kind}.{ext}")


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def is_stale(bundle):
    trained = to_datetime(bundle["meta"]["trained_at"])
    age = (datetime.now(timezone.utc) - trained).total_seconds()
    return age > MAX_MODEL_AGE_SECONDS


# ============================================================
# 1. ISOLATION FOREST
# ============================================================

def _robust_stats(X):
    median = np.median(X, axis=0)
    mad = np.median(np.abs(X - median), axis=0) * 1.4826
    return median, np.maximum(mad, FEATURE_MIN_SCALE)


def _regime_stats(X):
    """Statistik terpisah untuk beban menyala dan mati (untuk penjelasan anomali)."""
    on = X[:, 1] >= LOAD_ON_A
    stats = {}

    for name, mask in (("on", on), ("off", ~on)):
        sub = X[mask] if mask.sum() >= 20 else X
        stats[name] = _robust_stats(sub)

    return stats


def get_iforest(device_id):
    bundle = _cache["iforest"].get(device_id)
    if bundle is not None:
        return bundle

    path = _path(device_id, "iforest", "joblib")
    if not os.path.exists(path):
        return None

    import joblib

    bundle = joblib.load(path)
    _cache["iforest"][device_id] = bundle
    return bundle


def fit_iforest(device_id, rows, contamination=0.01):
    """
    Latih Isolation Forest dari riwayat pembacaan perangkat.

    contamination = perkiraan porsi data anomali (0.01 = 1%). Makin besar,
    makin banyak titik yang ditandai anomali.
    """
    from sklearn.ensemble import IsolationForest
    import joblib

    rows = clean_rows(rows)
    if len(rows) < MIN_ROWS_IFOREST:
        raise NotEnoughData("Isolation Forest", len(rows), MIN_ROWS_IFOREST)

    X = feature_matrix(rows)

    model = IsolationForest(
        n_estimators=200,
        contamination=float(contamination),
        random_state=42,
        n_jobs=1,
    ).fit(X)

    flagged = int(np.sum(model.predict(X) == -1))

    bundle = {
        "model": model,
        "stats": _regime_stats(X),   # pusat & sebaran data normal per kondisi ON/OFF
        "meta": {
            "trained_at": _now_iso(),
            "n_samples": int(len(rows)),
            "contamination": float(contamination),
            "flagged_in_training": flagged,
            "features": FEATURES,
            "data_from": to_datetime(rows[0]["time"]).isoformat(),
            "data_to": to_datetime(rows[-1]["time"]).isoformat(),
        },
    }

    joblib.dump(bundle, _path(device_id, "iforest", "joblib"))
    _cache["iforest"][device_id] = bundle
    return bundle


def score_iforest(bundle, rows):
    """
    Beri skor untuk setiap pembacaan (urut waktu).

    anomaly_score : makin tinggi makin tidak biasa (sekitar 0.5 = batas, mendekati 1 = sangat aneh)
    is_anomaly    : keputusan model
    reason        : fitur yang paling menyimpang (z-score robust) jika anomali

    Baris di luar batas fisik sensor selalu ditandai anomali.
    """
    results = [None] * len(rows)

    valid_idx = [i for i, r in enumerate(rows) if is_valid_row(r)]

    if valid_idx:
        X = feature_matrix([rows[i] for i in valid_idx])
        model = bundle["model"]

        raw = model.score_samples(X)               # makin kecil = makin anomali
        flags = model.predict(X) == -1
        # z-score dihitung terhadap kondisi yang sama (beban ON atau OFF)
        on = X[:, 1] >= LOAD_ON_A
        z = np.empty_like(X)

        for name, mask in (("on", on), ("off", ~on)):
            if mask.any():
                median, scale = bundle["stats"][name]
                z[mask] = (X[mask] - median) / scale

        for k, i in enumerate(valid_idx):
            reason = None

            if flags[k]:
                j = int(np.argmax(np.abs(z[k])))
                reason = {
                    "feature": FEATURES[j],
                    "z": round(float(z[k][j]), 1),
                    "direction": "high" if z[k][j] > 0 else "low",
                }

            results[i] = {
                "anomaly_score": round(float(-raw[k]), 4),
                "is_anomaly": bool(flags[k]),
                "reason": reason,
            }

    points = []

    for i, r in enumerate(rows):
        res = results[i] or {
            "anomaly_score": 1.0,
            "is_anomaly": True,
            "reason": {"feature": "data", "z": None, "direction": "invalid"},
        }

        points.append(
            {
                "time": to_datetime(r["time"]).isoformat() if r.get("time") is not None else None,
                "voltage": _num(r.get("voltage")),
                "current": _num(r.get("current")),
                "power": _num(r.get("power")),
                "frequency": _num(r.get("frequency")),
                "power_factor": _num(r.get("power_factor")),
                **res,
            }
        )

    return points


# ============================================================
# 2. LSTM - PREDIKSI DAYA
# ============================================================

def _make_lstm(hidden=32):
    import torch.nn as nn

    class PowerLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
            self.fc = nn.Linear(hidden, HORIZON)

        def forward(self, x):          # x: (batch, WINDOW, 1)
            out, _ = self.lstm(x)
            # Model memprediksi SELISIH terhadap nilai terakhir, jadi paling buruk
            # setara baseline "daya tetap" dan tidak melantur saat data tidak berpola.
            return x[:, -1, :] + self.fc(out[:, -1, :])   # (batch, HORIZON)

    return PowerLSTM()


def _windows(norm_segments):
    """Buat pasangan (WINDOW masa lalu -> HORIZON masa depan) di dalam tiap segmen."""
    X, y = [], []

    for seg in norm_segments:
        n = len(seg) - WINDOW - HORIZON + 1
        for i in range(max(n, 0)):
            X.append(seg[i : i + WINDOW])
            y.append(seg[i + WINDOW : i + WINDOW + HORIZON])

    if not X:
        return None, None

    return (
        np.asarray(X, dtype=np.float32)[..., None],
        np.asarray(y, dtype=np.float32),
    )


def get_lstm(device_id):
    bundle = _cache["lstm"].get(device_id)
    if bundle is not None:
        return bundle

    path = _path(device_id, "lstm", "pt")
    if not os.path.exists(path):
        return None

    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)

    model = _make_lstm()
    model.load_state_dict(saved["state"])
    model.eval()

    bundle = {
        "model": model,
        "mean": float(saved["mean"]),
        "std": float(saved["std"]),
        "meta": saved["meta"],
    }

    _cache["lstm"][device_id] = bundle
    return bundle


def fit_lstm(device_id, rows, epochs=40):
    """
    Latih LSTM univariat pada deret daya (W).

    Validasi memakai 20% data paling akhir (urutan waktu dijaga). Hasilnya
    dibandingkan dengan baseline sederhana "daya tidak berubah" supaya terlihat
    apakah LSTM benar-benar memberi nilai tambah.
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))

    rows = clean_rows(rows)

    segs = [
        np.array([float(r["power"]) for r in seg], dtype=np.float64)
        for seg in segments(rows)
    ]

    all_power = np.concatenate(segs) if segs else np.array([])
    if len(all_power) == 0:
        raise NotEnoughData("LSTM", 0, MIN_WINDOWS_LSTM + WINDOW + HORIZON)

    mean = float(all_power.mean())
    std = float(max(all_power.std(), 1.0))     # cegah pembagian dengan ~0

    X, y = _windows([(s - mean) / std for s in segs])

    if X is None or len(X) < MIN_WINDOWS_LSTM:
        have = 0 if X is None else len(X)
        raise NotEnoughData(
            "LSTM", have, MIN_WINDOWS_LSTM, "jendela data berurutan"
        )

    split = max(int(len(X) * 0.8), 1)
    Xtr, ytr = torch.from_numpy(X[:split]), torch.from_numpy(y[:split])
    Xva, yva = torch.from_numpy(X[split:]), torch.from_numpy(y[split:])

    if len(Xva) == 0:            # jaga-jaga data sangat sedikit
        Xva, yva = Xtr, ytr

    model = _make_lstm()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    best_loss, best_state, bad, patience, epochs_run = float("inf"), None, 0, 6, 0

    for epoch in range(int(epochs)):
        model.train()
        perm = torch.randperm(len(Xtr))

        for k in range(0, len(Xtr), 64):
            idx = perm[k : k + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()

        epochs_run = epoch + 1

        if val_loss < best_loss - 1e-5:
            best_loss, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        pred = model(Xva).numpy()

    mae = float(np.mean(np.abs(pred - yva.numpy())) * std)
    baseline = float(np.mean(np.abs(yva.numpy() - Xva[:, -1, 0].numpy()[:, None])) * std)

    meta = {
        "trained_at": _now_iso(),
        "n_samples": int(len(rows)),
        "n_windows": int(len(X)),
        "epochs_run": int(epochs_run),
        "window": WINDOW,
        "horizon": HORIZON,
        "val_mae_w": round(mae, 3),
        "baseline_mae_w": round(baseline, 3),
        "data_from": to_datetime(rows[0]["time"]).isoformat(),
        "data_to": to_datetime(rows[-1]["time"]).isoformat(),
    }

    torch.save(
        {"state": model.state_dict(), "mean": mean, "std": std, "meta": meta},
        _path(device_id, "lstm", "pt"),
    )

    bundle = {"model": model, "mean": mean, "std": std, "meta": meta}
    _cache["lstm"][device_id] = bundle
    return bundle


def forecast_lstm(bundle, rows):
    """Prediksi daya HORIZON langkah ke depan dari pembacaan terbaru (urut waktu)."""
    import torch

    rows = clean_rows(rows)
    segs = segments(rows)
    last = segs[-1] if segs else []

    if len(last) < WINDOW:
        raise NotEnoughData(
            "prediksi LSTM", len(last), WINDOW, "pembacaan terbaru yang berurutan"
        )

    last = last[-WINDOW:]
    power = np.array([float(r["power"]) for r in last])

    x = ((power - bundle["mean"]) / bundle["std"]).astype(np.float32)
    x = torch.from_numpy(x)[None, :, None]

    with torch.no_grad():
        pred = bundle["model"](x).numpy()[0]

    pred = np.clip(pred * bundle["std"] + bundle["mean"], 0.0, LIMITS["power"][1])

    times = [to_datetime(r["time"]) for r in last]
    deltas = [(b - a).total_seconds() for a, b in zip(times, times[1:])]
    step = float(np.clip(np.median(deltas), 1.0, 600.0)) if deltas else 5.0

    last_time = times[-1]
    age = (datetime.now(timezone.utc) - last_time).total_seconds()

    return {
        "horizon": HORIZON,
        "step_seconds": round(step, 2),
        "last_time": last_time.isoformat(),
        "latest_age_seconds": round(age, 1),
        "forecast": [
            {
                "time": datetime.fromtimestamp(
                    last_time.timestamp() + (k + 1) * step, tz=timezone.utc
                ).isoformat(),
                "power": round(float(p), 2),
            }
            for k, p in enumerate(pred)
        ],
    }


# ============================================================
# STATUS
# ============================================================

def model_status(device_id):
    iforest = get_iforest(device_id)
    lstm = get_lstm(device_id)

    return {
        "iforest": iforest["meta"] if iforest else None,
        "lstm": lstm["meta"] if lstm else None,
    }
