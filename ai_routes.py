"""
AMPERE - endpoint AI (FastAPI router).

Dipasang dari main.py lewat:
    from ai_routes import build_ai_router
    app.include_router(build_ai_router(engine))

Endpoint:
    GET  /api/ai/{device_id}/status          status model
    POST /api/ai/{device_id}/train           latih ulang Isolation Forest + LSTM
    POST /api/ai/{device_id}/train-daily     latih ulang LSTM harian (interval hari)
    GET  /api/ai/{device_id}/anomalies       skor anomali pembacaan terbaru
    GET  /api/ai/{device_id}/forecast        prediksi daya ke depan (LSTM detik)
    GET  /api/ai/{device_id}/forecast-daily  prediksi energi harian & estimasi biaya (LSTM hari)

Pengaturan lewat .env (semua opsional):
    AI_TRAIN_SINCE=2026-12-04T00:00:00+07:00   hanya latih dari data setelah waktu ini
                                              (pakai ini untuk membuang data dummy lama)
    AI_TRAIN_LIMIT=5000                       jumlah pembacaan terbaru untuk pelatihan
    AI_MODEL_DIR=models
    AI_MODEL_MAX_AGE_HOURS=24
    AI_DAILY_TZ=Asia/Jakarta
    AI_DAILY_CSV=train_180days_daily.csv
"""

import csv
import os
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import text

import ai_daily
import ai_models as ai


def _parse_since(value):
    if not value:
        return None

    dt = datetime.fromisoformat(value.strip())

    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)

    return dt


def build_ai_router(engine):

    router = APIRouter(prefix="/api/ai", tags=["AI"])

    train_limit = int(os.getenv("AI_TRAIN_LIMIT", "5000"))
    train_since = _parse_since(os.getenv("AI_TRAIN_SINCE"))
    daily_tz = os.getenv("AI_DAILY_TZ", "Asia/Jakarta")

    default_csv = os.path.join(os.path.dirname(__file__), "train_180days_daily.csv")
    env_csv = os.getenv("AI_DAILY_CSV")
    if env_csv:
        daily_csv_path = (
            env_csv
            if os.path.isabs(env_csv)
            else os.path.join(os.path.dirname(__file__), env_csv)
        )
    else:
        daily_csv_path = default_csv

    # --------------------------------------------------------
    # HELPER
    # --------------------------------------------------------

    def check_id(device_id):
        if not ai.SAFE_ID.match(device_id):
            raise HTTPException(status_code=422, detail="device_id tidak valid")

    def load_rows(device_id, limit, apply_since=True):
        """Ambil pembacaan terbaru, dikembalikan urut waktu naik."""
        sql = """
            SELECT time, voltage, current, power, energy, frequency, power_factor
            FROM smartplug_measurements
            WHERE device_id = :device_id
        """
        params = {"device_id": device_id, "limit": limit}

        if apply_since and train_since is not None:
            sql += " AND time >= :since"
            params["since"] = train_since

        sql += " ORDER BY time DESC LIMIT :limit"

        with engine.connect() as connection:
            rows = connection.execute(text(sql), params).mappings().all()

        rows = [dict(r) for r in rows]
        rows.reverse()
        return rows

    def load_daily_csv(device_id):
        """Muat dataset harian CSV untuk device_id jika tersedia sebagai fallback."""
        if not daily_csv_path or not os.path.exists(daily_csv_path):
            return []

        rows = []
        with open(daily_csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row_device = (row.get("device_id") or "").strip()
                if row_device and row_device != device_id:
                    continue
                rows.append(
                    {
                        "date": row.get("date"),
                        "total_energy_kwh": row.get("total_energy_kwh"),
                    }
                )
        return rows

    def _has_enough_daily_history(rows):
        cleaned = ai_daily.clean_daily_rows(rows)
        if len(cleaned) < ai_daily.MIN_DAYS_RAW:
            return False
        segs = ai_daily.daily_segments(cleaned)
        if not segs or len(segs[-1]) < ai_daily.WINDOW_DAYS:
            return False
        total_windows = sum(
            max(len(seg) - ai_daily.WINDOW_DAYS - ai_daily.HORIZON_DAYS + 1, 0)
            for seg in segs
        )
        return total_windows >= ai_daily.MIN_WINDOWS_LSTM_DAILY

    def load_daily_energy(device_id, apply_since=True):
        """
        Agregasi energi harian (kWh) dari tabel smartplug_measurements.
        Jika data DB belum mencapai syarat minimum (74 hari & 60 hari berurutan
        terakhir), gunakan dataset CSV harian untuk device_id jika tersedia.
        """
        since_clause = "AND time >= :since" if (apply_since and train_since is not None) else ""
        sql = f"""
            WITH ordered AS (
                SELECT
                    (time AT TIME ZONE :tz)::date AS day,
                    energy,
                    LAG(energy) OVER (ORDER BY time) AS prev_energy
                FROM smartplug_measurements
                WHERE device_id = :device_id
                {since_clause}
            )
            SELECT
                day AS date,
                ROUND(COALESCE(SUM(
                    CASE
                        WHEN prev_energy IS NULL THEN 0
                        WHEN energy >= prev_energy THEN energy - prev_energy
                        ELSE energy
                    END
                ), 0)::numeric, 6) AS total_energy_kwh
            FROM ordered
            GROUP BY day
            ORDER BY day ASC
        """
        params = {"device_id": device_id, "tz": daily_tz}
        if apply_since and train_since is not None:
            params["since"] = train_since

        with engine.connect() as connection:
            db_rows = [dict(r) for r in connection.execute(text(sql), params).mappings().all()]

        if _has_enough_daily_history(db_rows):
            return db_rows, "database"

        csv_rows = load_daily_csv(device_id)
        if _has_enough_daily_history(csv_rows):
            return csv_rows, "csv"

        return db_rows, "database"

    def run(work):
        """Terjemahkan error model menjadi respons HTTP yang jelas."""
        try:
            return work()

        except HTTPException:
            raise

        except ai.NotEnoughData as e:
            raise HTTPException(
                status_code=422,
                detail={
                    "success": False,
                    "code": "not_enough_data",
                    "message": str(e),
                    "have": e.have,
                    "need": e.need,
                },
            )

        except ImportError as e:
            raise HTTPException(
                status_code=503,
                detail={
                    "success": False,
                    "code": "missing_library",
                    "message": (
                        f"Library AI belum terpasang ({e.name}). "
                        "Jalankan: pip install numpy scikit-learn joblib torch"
                    ),
                },
            )

        except Exception as e:
            print("AI ERROR :", type(e).__name__, str(e))
            raise HTTPException(
                status_code=500,
                detail={
                    "success": False,
                    "code": "ai_error",
                    "message": f"{type(e).__name__}: {e}",
                },
            )

    # --------------------------------------------------------
    # STATUS
    # --------------------------------------------------------

    @router.get("/{device_id}/status")
    def status(device_id: str):
        check_id(device_id)

        def work():
            models = ai.model_status(device_id)
            models["lstm_daily"] = ai_daily.model_status_daily(device_id)
            return {
                "success": True,
                "device_id": device_id,
                "train_since": train_since.isoformat() if train_since else None,
                "models": models,
                "tariffs": ai_daily.PLN_TARIFFS,
            }

        return run(work)

    # --------------------------------------------------------
    # TRAIN
    # --------------------------------------------------------

    @router.post("/{device_id}/train")
    def train(
        device_id: str,
        contamination: float = Query(0.01, gt=0.0, le=0.2),
        epochs: int = Query(40, ge=5, le=200),
    ):
        check_id(device_id)

        def work():
            rows = load_rows(device_id, train_limit)

            result = {
                "success": False,
                "device_id": device_id,
                "rows_loaded": len(rows),
                "iforest": None,
                "lstm": None,
                "errors": {},
            }

            jobs = {
                "iforest": lambda: ai.fit_iforest(device_id, rows, contamination),
                "lstm": lambda: ai.fit_lstm(device_id, rows, epochs),
            }

            for kind, job in jobs.items():
                try:
                    with ai.device_lock(device_id, kind):
                        result[kind] = job()["meta"]

                except ai.NotEnoughData as e:
                    result["errors"][kind] = str(e)

                except ImportError as e:
                    result["errors"][kind] = (
                        f"Library belum terpasang ({e.name}). "
                        "Jalankan: pip install numpy scikit-learn joblib torch"
                    )

            result["success"] = bool(result["iforest"] or result["lstm"])
            return result

        return run(work)

    # --------------------------------------------------------
    # ANOMALI (Isolation Forest)
    # --------------------------------------------------------

    @router.get("/{device_id}/anomalies")
    def anomalies(device_id: str, limit: int = Query(100, ge=10, le=1000)):
        check_id(device_id)

        def work():
            trained_now = False

            with ai.device_lock(device_id, "iforest"):
                bundle = ai.get_iforest(device_id)

                if bundle is None:
                    bundle = ai.fit_iforest(
                        device_id, load_rows(device_id, train_limit)
                    )
                    trained_now = True

            # Data terbaru tidak dibatasi AI_TRAIN_SINCE
            points = ai.score_iforest(
                bundle, load_rows(device_id, limit, apply_since=False)
            )

            return {
                "success": True,
                "device_id": device_id,
                "model": bundle["meta"],
                "stale": ai.is_stale(bundle),
                "trained_now": trained_now,
                "count": len(points),
                "anomaly_count": sum(1 for p in points if p["is_anomaly"]),
                "latest": points[-1] if points else None,
                "data": points,
            }

        return run(work)

    # --------------------------------------------------------
    # PREDIKSI DAYA (LSTM)
    # --------------------------------------------------------

    @router.get("/{device_id}/forecast")
    def forecast(device_id: str):
        check_id(device_id)

        def work():
            trained_now = False

            with ai.device_lock(device_id, "lstm"):
                bundle = ai.get_lstm(device_id)

                if bundle is None:
                    bundle = ai.fit_lstm(
                        device_id, load_rows(device_id, train_limit)
                    )
                    trained_now = True

            recent = load_rows(device_id, ai.WINDOW * 3, apply_since=False)
            result = ai.forecast_lstm(bundle, recent)

            result.update(
                {
                    "success": True,
                    "device_id": device_id,
                    "model": bundle["meta"],
                    "stale": ai.is_stale(bundle),
                    "trained_now": trained_now,
                    "tariffs": ai_daily.PLN_TARIFFS,
                }
            )

            return result

        return run(work)

    # --------------------------------------------------------
    # PREDIKSI ENERGI HARIAN & KONVERSI BIAYA (LSTM HARIAN)
    # --------------------------------------------------------

    @router.post("/{device_id}/train-daily")
    def train_daily(
        device_id: str,
        epochs: int = Query(80, ge=10, le=300),
    ):
        check_id(device_id)

        def work():
            daily_rows, data_source = load_daily_energy(device_id)
            with ai.device_lock(device_id, "lstm_daily"):
                bundle = ai_daily.fit_lstm_daily(device_id, daily_rows, epochs)

            return {
                "success": True,
                "device_id": device_id,
                "data_source": data_source,
                "rows_loaded": len(daily_rows),
                "lstm_daily": bundle["meta"],
            }

        return run(work)

    @router.get("/{device_id}/forecast-daily")
    def forecast_daily(
        device_id: str,
        days: int = Query(ai_daily.HORIZON_DAYS, ge=1, le=ai_daily.MAX_FORECAST_DAYS),
        history_days: int = Query(30, ge=7, le=ai_daily.WINDOW_DAYS),
    ):
        check_id(device_id)

        def work():
            trained_now = False
            daily_rows, data_source = load_daily_energy(device_id)

            with ai.device_lock(device_id, "lstm_daily"):
                bundle = ai_daily.get_lstm_daily(device_id)

                if bundle is None:
                    bundle = ai_daily.fit_lstm_daily(device_id, daily_rows)
                    trained_now = True

            result = ai_daily.forecast_lstm_daily(
                bundle, daily_rows, days=days, history_days=history_days
            )
            result.update(
                {
                    "success": True,
                    "device_id": device_id,
                    "data_source": data_source,
                    "model": bundle["meta"],
                    "stale": ai_daily.is_stale(bundle),
                    "trained_now": trained_now,
                    "tariffs": ai_daily.PLN_TARIFFS,
                }
            )
            return result

        return run(work)

    return router
