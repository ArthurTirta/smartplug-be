

import copy
import os
from datetime import date, datetime, timedelta, timezone

import numpy as np

import ai_models as base
from ai_models import NotEnoughData, check_device_id  # noqa: F401 (dipakai ulang)

# ============================================================
# KONFIGURASI
# ============================================================

WINDOW_DAYS = 60     # riwayat harian yang dilihat model
HORIZON_DAYS = 14    # jumlah hari ke depan yang diprediksi

MIN_DAYS_RAW = WINDOW_DAYS + HORIZON_DAYS          # minimal data mentah (74 hari)
MIN_WINDOWS_LSTM_DAILY = 20                        # minimal jendela latih

MAX_ENERGY_KWH = 50.0   # batas akal sehat 1 hari (smart plug kecil) - di luar ini dibuang
MAX_FORECAST_DAYS = 30  # batas maksimal interval prediksi harian (hari)

# Tarif PLN Golongan R-1/TR (Reguler & Prabayar) sesuai tabel tarif listrik:
# 1.300 VA = Rp 1.444,70 / kWh, 2.200 VA = Rp 1.444,70 / kWh
PLN_TARIFFS = {
    "1300": {
        "va": 1300,
        "label": "1.300 VA",
        "golongan": "R-1/TR",
        "rate_idr_per_kwh": 1444.70,
        "min_hours_per_month": 40,
    },
    "2200": {
        "va": 2200,
        "label": "2.200 VA",
        "golongan": "R-1/TR",
        "rate_idr_per_kwh": 1444.70,
        "min_hours_per_month": 40,
    },
}

_cache = {}


# ============================================================
# UTILITAS DATA
# ============================================================

def _to_date(value):
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    return datetime.fromisoformat(str(value)).date()


def _num(value):
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def is_valid_daily_row(row):
    if row.get("date") is None:
        return False
    try:
        _to_date(row["date"])
    except (ValueError, TypeError):
        return False

    v = _num(row.get("total_energy_kwh"))
    return v is not None and 0.0 <= v <= MAX_ENERGY_KWH


def clean_daily_rows(rows):
    """Bersihkan lalu urutkan naik berdasarkan tanggal, buang duplikat tanggal (ambil terakhir)."""
    rows = [r for r in rows if is_valid_daily_row(r)]
    by_date = {}
    for r in rows:
        by_date[_to_date(r["date"])] = r
    return [by_date[d] for d in sorted(by_date)]


def daily_segments(rows):
    """Pecah deret di setiap celah > 1 hari (ada tanggal yang hilang / device offline)."""
    result, current, prev = [], [], None

    for r in rows:
        d = _to_date(r["date"])

        if prev is not None and (d - prev).days > 1:
            if current:
                result.append(current)
            current = []

        current.append(r)
        prev = d

    if current:
        result.append(current)

    return result


# ============================================================
# PENYIMPANAN
# ============================================================

def _path(device_id, ext):
    check_device_id(device_id)
    os.makedirs(base.MODEL_DIR, exist_ok=True)
    return os.path.join(base.MODEL_DIR, f"{device_id}_lstm_daily.{ext}")


def is_stale(bundle):
    return base.is_stale(bundle)


# ============================================================
# MODEL
# ============================================================

def _make_lstm_daily(hidden=16):
    import torch.nn as nn

    class DailyEnergyLSTM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=1, hidden_size=hidden, batch_first=True)
            self.fc = nn.Linear(hidden, HORIZON_DAYS)

        def forward(self, x):   # x: (batch, WINDOW_DAYS, 1)
            out, _ = self.lstm(x)
            # Prediksi SELISIH terhadap energi hari terakhir, jadi paling buruk
            # setara baseline "energi harian sama seperti kemarin".
            return x[:, -1, :] + self.fc(out[:, -1, :])   # (batch, HORIZON_DAYS)

    return DailyEnergyLSTM()


def _windows(norm_segments):
    X, y = [], []

    for seg in norm_segments:
        n = len(seg) - WINDOW_DAYS - HORIZON_DAYS + 1
        for i in range(max(n, 0)):
            X.append(seg[i : i + WINDOW_DAYS])
            y.append(seg[i + WINDOW_DAYS : i + WINDOW_DAYS + HORIZON_DAYS])

    if not X:
        return None, None

    return (
        np.asarray(X, dtype=np.float32)[..., None],
        np.asarray(y, dtype=np.float32),
    )


def get_lstm_daily(device_id):
    bundle = _cache.get(device_id)
    if bundle is not None:
        return bundle

    path = _path(device_id, "pt")
    if not os.path.exists(path):
        return None

    import torch

    saved = torch.load(path, map_location="cpu", weights_only=True)

    model = _make_lstm_daily()
    model.load_state_dict(saved["state"])
    model.eval()

    bundle = {
        "model": model,
        "mean": float(saved["mean"]),
        "std": float(saved["std"]),
        "meta": saved["meta"],
    }

    _cache[device_id] = bundle
    return bundle


def fit_lstm_daily(device_id, rows, epochs=80):
    """
    Latih LSTM univariat pada deret TOTAL ENERGI HARIAN (kWh).

    rows: list of {"date": ..., "total_energy_kwh": ...}, boleh tidak urut.
    Validasi memakai 20% hari paling akhir (urutan waktu dijaga), dibandingkan
    dengan baseline "energi hari ini = energi kemarin" (persistence).
    """
    import torch
    import torch.nn as nn

    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(max(1, min(2, os.cpu_count() or 1)))

    rows = clean_daily_rows(rows)

    if len(rows) < MIN_DAYS_RAW:
        raise NotEnoughData(
            "LSTM harian", len(rows), MIN_DAYS_RAW, "hari data"
        )

    segs = [
        np.array([float(r["total_energy_kwh"]) for r in seg], dtype=np.float64)
        for seg in daily_segments(rows)
    ]

    all_energy = np.concatenate(segs) if segs else np.array([])
    if len(all_energy) == 0:
        raise NotEnoughData("LSTM harian", 0, MIN_DAYS_RAW, "hari data")

    mean = float(all_energy.mean())
    std = float(max(all_energy.std(), 0.001))     # cegah pembagian dengan ~0

    X, y = _windows([(s - mean) / std for s in segs])

    if X is None or len(X) < MIN_WINDOWS_LSTM_DAILY:
        have = 0 if X is None else len(X)
        raise NotEnoughData(
            "LSTM harian", have, MIN_WINDOWS_LSTM_DAILY, "jendela 60+14 hari berurutan"
        )

    split = max(int(len(X) * 0.8), 1)
    Xtr, ytr = torch.from_numpy(X[:split]), torch.from_numpy(y[:split])
    Xva, yva = torch.from_numpy(X[split:]), torch.from_numpy(y[split:])

    if len(Xva) == 0:
        Xva, yva = Xtr, ytr

    model = _make_lstm_daily()
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    best_loss, best_state, bad, patience, epochs_run = float("inf"), None, 0, 8, 0

    for epoch in range(int(epochs)):
        model.train()
        perm = torch.randperm(len(Xtr))

        for k in range(0, len(Xtr), 32):
            idx = perm[k : k + 32]
            optimizer.zero_grad()
            loss = loss_fn(model(Xtr[idx]), ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = loss_fn(model(Xva), yva).item()

        epochs_run = epoch + 1

        if val_loss < best_loss - 1e-6:
            best_loss, best_state, bad = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        pred = model(Xva).numpy()

    pred_kwh = pred * std + mean
    actual_kwh = yva.numpy() * std + mean

    mae = float(np.mean(np.abs(pred_kwh - actual_kwh)))

    last_val_kwh = Xva[:, -1, 0].numpy()[:, None] * std + mean
    baseline = float(np.mean(np.abs(actual_kwh - last_val_kwh)))

    # MAPE hanya dihitung pada hari dengan energi aktual > 0.005 kWh (ada
    # charging) supaya hari tanpa pemakaian (energi~0) tidak merusak persentase.
    active = actual_kwh > 0.005
    mape = (
        float(np.mean(np.abs((pred_kwh[active] - actual_kwh[active]) / actual_kwh[active])) * 100)
        if active.any()
        else None
    )

    meta = {
        "trained_at": base._now_iso(),
        "granularity": "daily",
        "n_days": int(len(rows)),
        "n_windows": int(len(X)),
        "epochs_run": int(epochs_run),
        "window_days": WINDOW_DAYS,
        "horizon_days": HORIZON_DAYS,
        "val_mae_kwh": round(mae, 4),
        "baseline_mae_kwh": round(baseline, 4),
        "val_mape_pct": round(mape, 1) if mape is not None else None,
        "data_from": _to_date(rows[0]["date"]).isoformat(),
        "data_to": _to_date(rows[-1]["date"]).isoformat(),
    }

    torch.save(
        {"state": model.state_dict(), "mean": mean, "std": std, "meta": meta},
        _path(device_id, "pt"),
    )

    bundle = {"model": model, "mean": mean, "std": std, "meta": meta}
    _cache[device_id] = bundle
    return bundle


def energy_to_avg_power_w(energy_kwh):
    """Konversi energi harian (kWh/hari) menjadi daya rata-rata 24 jam (Watt)."""
    return round(float(energy_kwh) * 1000.0 / 24.0, 2)


def convert_kwh_to_idr(energy_kwh, va_key):
    """Konversi energi (kWh) ke Rupiah sesuai tarif PLN Gol. R-1/TR."""
    tariff = PLN_TARIFFS[str(va_key)]
    return round(float(energy_kwh) * tariff["rate_idr_per_kwh"], 2)


def _format_daily_point(date_str, energy_kwh, day=None):
    kwh = float(energy_kwh)
    point = {
        "date": date_str,
        "energy_kwh": round(kwh, 4),
        "avg_power_w": energy_to_avg_power_w(kwh),
        "cost_idr_1300": convert_kwh_to_idr(kwh, "1300"),
        "cost_idr_2200": convert_kwh_to_idr(kwh, "2200"),
    }
    if day is not None:
        point["day"] = int(day)
    return point


def build_tariff_summary(pred_kwh):
    """Ringkasan energi dan konversi biaya listrik untuk asumsi 1.300 VA dan 2.200 VA."""
    n_days = max(len(pred_kwh), 1)
    total_kwh = float(np.sum(pred_kwh))
    avg_daily_kwh = total_kwh / n_days
    projected_30d_kwh = avg_daily_kwh * 30.0

    tariffs = {}
    for key, info in PLN_TARIFFS.items():
        rate = info["rate_idr_per_kwh"]
        min_bill_kwh = (info["va"] / 1000.0) * info["min_hours_per_month"]
        tariffs[key] = {
            "va": info["va"],
            "label": info["label"],
            "golongan": info["golongan"],
            "rate_idr_per_kwh": rate,
            "interval_cost_idr": round(total_kwh * rate, 2),
            "daily_avg_cost_idr": round(avg_daily_kwh * rate, 2),
            "monthly_projected_cost_idr": round(projected_30d_kwh * rate, 2),
            "reguler_min_kwh_month": round(min_bill_kwh, 2),
            "reguler_min_bill_idr": round(min_bill_kwh * rate, 2),
        }

    return {
        "days": len(pred_kwh),
        "total_energy_kwh": round(total_kwh, 4),
        "avg_daily_energy_kwh": round(avg_daily_kwh, 4),
        "avg_power_w": energy_to_avg_power_w(avg_daily_kwh),
        "min_energy_kwh": round(float(np.min(pred_kwh)), 4) if len(pred_kwh) else 0.0,
        "max_energy_kwh": round(float(np.max(pred_kwh)), 4) if len(pred_kwh) else 0.0,
        "projected_30d_energy_kwh": round(projected_30d_kwh, 4),
        "tariffs": tariffs,
    }


def forecast_lstm_daily(bundle, rows, days=HORIZON_DAYS, history_days=30):
    """Prediksi total energi harian untuk `days` hari ke depan (1..MAX_FORECAST_DAYS)."""
    import torch

    days = max(1, min(int(days), MAX_FORECAST_DAYS))
    history_days = max(1, min(int(history_days), WINDOW_DAYS))

    rows = clean_daily_rows(rows)
    segs = daily_segments(rows)
    last = segs[-1] if segs else []

    if len(last) < WINDOW_DAYS:
        raise NotEnoughData(
            "prediksi LSTM harian", len(last), WINDOW_DAYS, "hari terakhir yang berurutan"
        )

    last = last[-WINDOW_DAYS:]
    energy = np.array([float(r["total_energy_kwh"]) for r in last], dtype=np.float64)

    # Energi tidak boleh negatif; batas atas = 5x nilai terbesar pada jendela
    # terbaru supaya prediksi rollout tidak melantur.
    ceiling = max(float(energy.max()) * 5.0, 0.01)

    window = energy.copy()
    preds = []
    while len(preds) < days:
        x = ((window - bundle["mean"]) / bundle["std"]).astype(np.float32)
        x = torch.from_numpy(x)[None, :, None]

        with torch.no_grad():
            pred = bundle["model"](x).numpy()[0]

        step_kwh = np.clip(pred * bundle["std"] + bundle["mean"], 0.0, ceiling)
        preds.extend(step_kwh.tolist())
        if len(preds) < days:
            window = np.concatenate([window, step_kwh])[-WINDOW_DAYS:]

    pred_kwh = np.round(np.array(preds[:days], dtype=np.float64), 4)
    last_date = _to_date(last[-1]["date"])

    history = [
        _format_daily_point(_to_date(r["date"]).isoformat(), r["total_energy_kwh"])
        for r in last[-history_days:]
    ]

    forecast = [
        _format_daily_point(
            (last_date + timedelta(days=k + 1)).isoformat(),
            v,
            day=k + 1,
        )
        for k, v in enumerate(pred_kwh)
    ]

    return {
        "horizon_days": days,
        "direct_horizon_days": HORIZON_DAYS,
        "is_rollout": days > HORIZON_DAYS,
        "window_days": WINDOW_DAYS,
        "last_date": last_date.isoformat(),
        "history": history,
        "forecast": forecast,
        "summary": build_tariff_summary(pred_kwh),
    }


# ============================================================
# STATUS
# ============================================================

def model_status_daily(device_id):
    bundle = get_lstm_daily(device_id)
    return bundle["meta"] if bundle else None