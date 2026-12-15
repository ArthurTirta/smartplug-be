"""
AMPERE - latih & evaluasi Isolation Forest + LSTM secara OFFLINE,
langsung dari file CSV (train_7days_normal.csv, test_day8_anomalies.csv),
tanpa perlu database atau FastAPI berjalan.

Tujuan: menjawab 2 pertanyaan sebelum dipakai di sistem asli -
  1. Seberapa akurat Isolation Forest mendeteksi anomali yang sudah dilabeli?
     (precision/recall dibandingkan kolom is_anomaly di test_day8_anomalies.csv)
  2. Seberapa akurat LSTM memprediksi daya? (MAPE pada hari yang di-hold-out,
     tidak ikut dilatih, supaya hasilnya jujur - bukan angka dari data latih)

Pakai ulang ai_models.py yang sudah ada (folder ai_out), supaya model yang
diuji di sini PERSIS SAMA dengan yang dipakai endpoint /api/ai/* di backend.

Jalankan: python3 train_and_evaluate.py
"""

import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "/home/claude/ai_out")   # folder berisi ai_models.py
import ai_models as ai

TRAIN_CSV = "train_7days_normal.csv"
TEST_CSV = "test_day8_anomalies.csv"

# Device_id terpisah dari device asli di produksi, supaya model hasil
# eksperimen ini tidak menimpa model SP002 yang mungkin sudah ada.
DEVICE_ID = "SP002_SYNTH"

ROWS_PER_DAY = 17280


def load_rows(csv_path):
    df = pd.read_csv(csv_path)
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df.to_dict("records")


def main():
    train_df = pd.read_csv(TRAIN_CSV)
    train_df["time"] = pd.to_datetime(train_df["time"], utc=True)

    test_rows = load_rows(TEST_CSV)

    # Hari 7 disisihkan (TIDAK ikut melatih LSTM) supaya evaluasi MAPE jujur.
    lstm_train_df = train_df.iloc[: 6 * ROWS_PER_DAY]
    holdout_day7_df = train_df.iloc[6 * ROWS_PER_DAY :]

    lstm_train_rows = lstm_train_df.to_dict("records")
    holdout_rows = holdout_day7_df.to_dict("records")
    iforest_train_rows = train_df.to_dict("records")   # iforest pakai semua 7 hari

    # ========================================================
    # 1. ISOLATION FOREST
    # ========================================================
    print("=" * 60)
    print("MELATIH ISOLATION FOREST (7 hari data normal)")
    print("=" * 60)

    t0 = time.time()
    bundle_if = ai.fit_iforest(DEVICE_ID, iforest_train_rows, contamination=0.01)
    print(f"Selesai dalam {time.time() - t0:.1f} detik")
    print("Meta:", bundle_if["meta"])

    print("\nMenguji terhadap test_day8_anomalies.csv (yang sudah dilabeli)...")
    scored = ai.score_iforest(bundle_if, test_rows)

    y_true = np.array([r["is_anomaly"] for r in test_rows])
    y_pred = np.array([1 if p["is_anomaly"] else 0 for p in scored])

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else float("nan")

    print(f"\nConfusion matrix (threshold bawaan model, contamination=0.01):")
    print(f"  TP={tp}  FP={fp}")
    print(f"  FN={fn}  TN={tn}")
    print(f"\nPrecision : {precision:.1%}   (target spesifikasi: > 85%)")
    print(f"Recall    : {recall:.1%}")
    print(f"F1-score  : {f1:.3f}")

    # Precision per skenario anomali (biar kelihatan mana yang paling mudah/susah)
    labels_by_type = {
        "voltage_sag (186-190V)": test_rows and [
            r for r in test_rows if r["is_anomaly"] == 1 and r["voltage"] < 200
        ],
    }
    sag_idx = [i for i, r in enumerate(test_rows) if r["is_anomaly"] == 1 and r["voltage"] < 200]
    stuck_idx = [
        i for i, r in enumerate(test_rows)
        if r["is_anomaly"] == 1 and r["voltage"] >= 200 and r["current"] > 0.3
    ]
    spike_idx = [
        i for i, r in enumerate(test_rows)
        if r["is_anomaly"] == 1 and r["voltage"] >= 200 and r["power_factor"] > 0.7
    ]

    for name, idx in (("Voltage sag", sag_idx), ("Stuck load", stuck_idx), ("Phantom spike", spike_idx)):
        if idx:
            hit = sum(1 for i in idx if y_pred[i] == 1)
            print(f"  -> {name:16s}: {hit}/{len(idx)} baris terdeteksi ({hit/len(idx):.0%})")

    # ========================================================
    # 2. LSTM
    # ========================================================
    print("\n" + "=" * 60)
    print("MELATIH LSTM (hari 1-6, hari ke-7 DISISIHKAN untuk evaluasi)")
    print("=" * 60)

    t0 = time.time()
    bundle_lstm = ai.fit_lstm(DEVICE_ID, lstm_train_rows, epochs=40)
    print(f"Selesai dalam {time.time() - t0:.1f} detik")
    print("Meta:", bundle_lstm["meta"])

    print("\nMengevaluasi rolling forecast pada hari ke-7 (data belum pernah dilihat model)...")
    clean_holdout = ai.clean_rows(holdout_rows)

    step = ai.WINDOW + ai.HORIZON
    abs_errors, pct_errors = [], []

    t0 = time.time()
    n_blocks = 0
    for i in range(0, len(clean_holdout) - step, step):
        context = clean_holdout[i : i + ai.WINDOW]
        actual = clean_holdout[i + ai.WINDOW : i + ai.WINDOW + ai.HORIZON]

        try:
            result = ai.forecast_lstm(bundle_lstm, context)
        except ai.NotEnoughData:
            continue

        n_blocks += 1
        pred = [p["power"] for p in result["forecast"]]
        true = [r["power"] for r in actual]

        for p, a in zip(pred, true):
            abs_errors.append(abs(p - a))
            if a > 1.0:   # MAPE hanya dihitung saat ada beban nyata (hindari bagi 0 saat idle)
                pct_errors.append(abs(p - a) / a)

    print(f"Selesai dalam {time.time() - t0:.1f} detik, {n_blocks} blok forecast dievaluasi")

    mae = np.mean(abs_errors)
    mape = np.mean(pct_errors) * 100

    print(f"\nMAE  (semua kondisi, termasuk idle) : {mae:.3f} W")
    print(f"MAPE (hanya saat ada beban > 1W)     : {mape:.1f}%   (target spesifikasi: < 15%)")
    print(f"Jumlah titik dipakai untuk MAPE       : {len(pct_errors)}")

    print("\n" + "=" * 60)
    print("RINGKASAN")
    print("=" * 60)
    print(f"Isolation Forest -> precision {precision:.1%}, recall {recall:.1%}")
    print(f"LSTM             -> MAPE {mape:.1f}% pada data hold-out (belum pernah dilatih)")
    print("Model tersimpan di folder 'models/' (MODEL_DIR), siap dipakai ulang lewat ai_routes.py")


if __name__ == "__main__":
    main()
