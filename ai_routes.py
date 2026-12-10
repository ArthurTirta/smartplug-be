"""
AMPERE - endpoint AI (FastAPI router).

Dipasang dari main.py lewat:
    from ai_routes import build_ai_router
    app.include_router(build_ai_router(engine))

Endpoint:
    GET  /api/ai/{device_id}/status     status model
    POST /api/ai/{device_id}/train      latih ulang Isolation Forest + LSTM
    GET  /api/ai/{device_id}/anomalies  skor anomali pembacaan terbaru
    GET  /api/ai/{device_id}/forecast   prediksi daya ke depan (LSTM)

Pengaturan lewat .env (semua opsional):
    AI_TRAIN_SINCE=2026-12-04T00:00:00+07:00   hanya latih dari data setelah waktu ini
                                              (pakai ini untuk membuang data dummy lama)
    AI_TRAIN_LIMIT=5000                       jumlah pembacaan terbaru untuk pelatihan
    AI_MODEL_DIR=models
    AI_MODEL_MAX_AGE_HOURS=24
"""

import os
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import text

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
            return {
                "success": True,
                "device_id": device_id,
                "train_since": train_since.isoformat() if train_since else None,
                "models": ai.model_status(device_id),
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
                }
            )

            return result

        return run(work)

    return router
