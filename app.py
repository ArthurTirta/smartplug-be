import os
import re
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import NoReturn, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from ai_routes import build_ai_router
# ============================================================
# ENVIRONMENT
# ============================================================

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError(
        "DATABASE_URL tidak ditemukan.\n"
        "Pastikan file .env berisi:\n"
        "DATABASE_URL=postgresql://USERNAME:PASSWORD@HOST:PORT/DATABASE"
    )

# true  = ESP32 baru otomatis terdaftar saat pertama kali mengirim data
# false = hanya perangkat yang sudah didaftarkan (lewat dashboard) yang diterima
AUTO_REGISTER = os.getenv("AUTO_REGISTER_DEVICES", "true").lower() == "true"

# Perangkat dianggap online jika mengirim data dalam rentang ini (detik).
# ESP32 mengirim tiap 5 detik, jadi 20 detik memberi toleransi.
ONLINE_WINDOW_SECONDS = int(os.getenv("ONLINE_WINDOW_SECONDS", "20"))

CORS_ORIGINS = [
    o.strip()
    for o in os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8081,http://127.0.0.1:8081",
    ).split(",")
    if o.strip()
]

DEVICE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,32}$")


# ============================================================
# DATABASE ENGINE (Supabase)
# ============================================================

engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_recycle=1800,
    connect_args={"sslmode": "require"},
)


# ============================================================
# SQL
# ============================================================

CREATE_DEVICES_TABLE = """
CREATE TABLE IF NOT EXISTS devices (
    device_id     TEXT PRIMARY KEY,
    name          TEXT,
    location      TEXT,
    relay_command TEXT NOT NULL DEFAULT 'off',  -- perintah dari dashboard
    relay_state   TEXT,                         -- status aktual dilaporkan ESP32
    last_seen     TIMESTAMPTZ,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
)
"""

# Daftarkan otomatis device yang sudah punya data di tabel pengukuran
BACKFILL_DEVICES = """
INSERT INTO devices (device_id, name, last_seen)
SELECT device_id, device_id, MAX(time)
FROM smartplug_measurements
GROUP BY device_id
ON CONFLICT (device_id) DO NOTHING
"""

DEVICE_COLUMNS = f"""
    device_id,
    name,
    location,
    relay_command,
    relay_state,
    created_at,
    last_seen,
    (last_seen IS NOT NULL
     AND last_seen > NOW() - INTERVAL '{ONLINE_WINDOW_SECONDS} seconds') AS online
"""

# Daftarkan (jika belum ada) + catat last_seen & status relay, kembalikan perintah relay
UPSERT_DEVICE = """
INSERT INTO devices (device_id, name, relay_state, last_seen)
VALUES (:device_id, :device_id, :relay_state, :time)
ON CONFLICT (device_id) DO UPDATE SET
    relay_state = COALESCE(EXCLUDED.relay_state, devices.relay_state),
    last_seen   = EXCLUDED.last_seen
RETURNING relay_command
"""

# Sama, tetapi hanya untuk perangkat yang sudah terdaftar
TOUCH_DEVICE = """
UPDATE devices SET
    relay_state = COALESCE(:relay_state, relay_state),
    last_seen   = :time
WHERE device_id = :device_id
RETURNING relay_command
"""

INSERT_MEASUREMENT = """
INSERT INTO smartplug_measurements (
    time, device_id, voltage, current, power, energy, frequency, power_factor
)
VALUES (
    :time, :device_id, :voltage, :current, :power, :energy, :frequency, :power_factor
)
"""

MEASUREMENT_COLUMNS = """
    time, device_id, voltage, current, power, energy, frequency, power_factor
"""


# ============================================================
# STARTUP
# ============================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        with engine.begin() as connection:
            connection.execute(text(CREATE_DEVICES_TABLE))
            connection.execute(text(BACKFILL_DEVICES))
        print("DATABASE : tabel 'devices' siap")
    except Exception as e:
        print("DATABASE : gagal menyiapkan tabel 'devices'")
        print("Error Type :", type(e).__name__)
        print("Error      :", str(e))
    yield


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="AMPERE Smart Plug API",
    description="API untuk menerima data Smart Plug ESP32 dan mengontrol relay",
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(build_ai_router(engine))

# ============================================================
# DATA MODEL
# ============================================================

class SmartPlugData(BaseModel):
    device_id: str

    voltage: float
    current: float
    power: float
    energy: float
    frequency: float
    power_factor: float

    # Status relay aktual yang dilaporkan ESP32 ("on" / "off")
    relay: Optional[str] = None


class DeviceCreate(BaseModel):
    device_id: str
    name: Optional[str] = None
    location: Optional[str] = None


class DeviceUpdate(BaseModel):
    name: Optional[str] = None
    location: Optional[str] = None


class RelayCommand(BaseModel):
    state: str  # "on" atau "off"


# ============================================================
# HELPER
# ============================================================

def db_error(label: str, e: Exception) -> NoReturn:
    print("\n================================")
    print(label)
    print("================================")
    print("Error Type :", type(e).__name__)
    print("Error      :", str(e))

    raise HTTPException(
        status_code=500,
        detail={
            "success": False,
            "message": label,
            "error_type": type(e).__name__,
            "error": str(e),
        },
    )


def check_device_id(device_id: str) -> None:
    if not DEVICE_ID_PATTERN.match(device_id):
        raise HTTPException(
            status_code=422,
            detail=(
                "device_id hanya boleh berisi huruf, angka, '-' dan '_' "
                "(maksimal 32 karakter)"
            ),
        )


def fetch_device(connection, device_id: str):
    row = connection.execute(
        text(f"SELECT {DEVICE_COLUMNS} FROM devices WHERE device_id = :device_id"),
        {"device_id": device_id},
    ).mappings().first()

    return dict(row) if row else None


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def root():
    return {
        "success": True,
        "message": "AMPERE Smart Plug API is running",
        "version": "2.0.0",
    }


# ============================================================
# HEALTH / DEBUG
# ============================================================

@app.get("/api/smartplug/health")
def health_check():
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT 1")).fetchone()

        return {"success": True, "database": "connected"}

    except Exception as e:
        db_error("DATABASE HEALTH CHECK FAILED", e)


@app.get("/api/smartplug/db-info")
def database_info():
    try:
        with engine.connect() as connection:
            row = connection.execute(
                text(
                    """
                    SELECT
                        current_database() AS database,
                        current_schema() AS schema,
                        current_user AS user
                    """
                )
            ).mappings().first()

        return {
            "success": True,
            "database": row["database"],
            "schema": row["schema"],
            "user": row["user"],
        }

    except Exception as e:
        db_error("DATABASE INFO FAILED", e)


@app.get("/api/smartplug/check-table")
def check_table():
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    """
                    SELECT table_schema, table_name
                    FROM information_schema.tables
                    WHERE table_name IN ('smartplug_measurements', 'devices')
                    ORDER BY table_schema, table_name
                    """
                )
            ).mappings().all()

        return {
            "success": True,
            "count": len(rows),
            "tables": [dict(r) for r in rows],
        }

    except Exception as e:
        db_error("CHECK TABLE FAILED", e)


# ============================================================
# RECEIVE SMART PLUG DATA (dari ESP32)
# Balasan memuat perintah relay terbaru dari dashboard.
# ============================================================

@app.post("/api/smartplug/data")
def receive_smartplug_data(data: SmartPlugData):

    check_device_id(data.device_id)

    timestamp = datetime.now(timezone.utc)

    relay_state = None
    if data.relay is not None and data.relay.lower() in ("on", "off"):
        relay_state = data.relay.lower()

    print("\n========================================")
    print("DATA DARI ESP32")
    print("========================================")
    print("Device ID    :", data.device_id)
    print("Voltage      :", data.voltage, "V")
    print("Current      :", data.current, "A")
    print("Power        :", data.power, "W")
    print("Energy       :", data.energy, "kWh")
    print("Frequency    :", data.frequency, "Hz")
    print("Power Factor :", data.power_factor)
    print("Relay        :", relay_state)
    print("Timestamp    :", timestamp)
    print("========================================")

    device_params = {
        "device_id": data.device_id,
        "relay_state": relay_state,
        "time": timestamp,
    }

    measurement_params = {
        "time": timestamp,
        "device_id": data.device_id,
        "voltage": data.voltage,
        "current": data.current,
        "power": data.power,
        "energy": data.energy,
        "frequency": data.frequency,
        "power_factor": data.power_factor,
    }

    try:
        with engine.begin() as connection:

            if AUTO_REGISTER:
                row = connection.execute(text(UPSERT_DEVICE), device_params).first()
            else:
                row = connection.execute(text(TOUCH_DEVICE), device_params).first()

                if row is None:
                    raise HTTPException(
                        status_code=404,
                        detail={
                            "success": False,
                            "message": (
                                f"Device '{data.device_id}' belum terdaftar. "
                                "Daftarkan dulu lewat dashboard."
                            ),
                        },
                    )

            relay_command = row[0]

            connection.execute(text(INSERT_MEASUREMENT), measurement_params)

        print("DATABASE     : INSERT SUCCESS")
        print("Relay cmd    :", relay_command)
        print("========================================")

        return {
            "success": True,
            "message": "Data berhasil diterima dan disimpan",
            "device_id": data.device_id,
            "timestamp": timestamp,
            "relay": relay_command,
        }

    except HTTPException:
        raise

    except SQLAlchemyError as e:
        # HTTP 500 supaya ESP32 tahu server gagal menyimpan
        db_error("Data diterima tetapi gagal disimpan ke database", e)

    except Exception as e:
        db_error("Terjadi error pada server", e)


# ============================================================
# DEVICES (CRUD)
# ============================================================

@app.get("/api/devices")
def list_devices():
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text(f"SELECT {DEVICE_COLUMNS} FROM devices ORDER BY device_id")
            ).mappings().all()

        return {
            "success": True,
            "count": len(rows),
            "data": [dict(r) for r in rows],
        }

    except Exception as e:
        db_error("LIST DEVICES FAILED", e)


@app.get("/api/devices/{device_id}")
def get_device(device_id: str):
    try:
        with engine.connect() as connection:
            device = fetch_device(connection, device_id)

        if device is None:
            raise HTTPException(
                status_code=404,
                detail=f"Device '{device_id}' tidak ditemukan",
            )

        return {"success": True, "data": device}

    except HTTPException:
        raise

    except Exception as e:
        db_error("GET DEVICE FAILED", e)


@app.post("/api/devices", status_code=201)
def create_device(body: DeviceCreate):

    device_id = body.device_id.strip()
    check_device_id(device_id)

    name = (body.name or "").strip() or device_id
    location = (body.location or "").strip() or None

    try:
        with engine.begin() as connection:
            created = connection.execute(
                text(
                    """
                    INSERT INTO devices (device_id, name, location)
                    VALUES (:device_id, :name, :location)
                    ON CONFLICT (device_id) DO NOTHING
                    RETURNING device_id
                    """
                ),
                {"device_id": device_id, "name": name, "location": location},
            ).first()

            if created is None:
                raise HTTPException(
                    status_code=409,
                    detail=f"Device '{device_id}' sudah ada",
                )

            device = fetch_device(connection, device_id)

        return {"success": True, "data": device}

    except HTTPException:
        raise

    except Exception as e:
        db_error("CREATE DEVICE FAILED", e)


@app.put("/api/devices/{device_id}")
def update_device(device_id: str, body: DeviceUpdate):

    name = body.name.strip() if body.name is not None else None
    if name == "":
        name = device_id

    # string kosong pada lokasi = hapus lokasi
    location = body.location.strip() if body.location is not None else None

    try:
        with engine.begin() as connection:
            updated = connection.execute(
                text(
                    """
                    UPDATE devices SET
                        name     = COALESCE(:name, name),
                        location = COALESCE(:location, location)
                    WHERE device_id = :device_id
                    RETURNING device_id
                    """
                ),
                {"device_id": device_id, "name": name, "location": location},
            ).first()

            if updated is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Device '{device_id}' tidak ditemukan",
                )

            device = fetch_device(connection, device_id)

        return {"success": True, "data": device}

    except HTTPException:
        raise

    except Exception as e:
        db_error("UPDATE DEVICE FAILED", e)


@app.delete("/api/devices/{device_id}")
def delete_device(device_id: str, delete_data: bool = False):
    """
    Hapus perangkat. Dengan delete_data=true, riwayat pengukurannya
    ikut dihapus. Jika ESP32 masih menyala dan AUTO_REGISTER aktif,
    perangkat akan terdaftar lagi saat mengirim data berikutnya.
    """
    try:
        with engine.begin() as connection:

            if delete_data:
                connection.execute(
                    text("DELETE FROM smartplug_measurements WHERE device_id = :device_id"),
                    {"device_id": device_id},
                )

            result = connection.execute(
                text("DELETE FROM devices WHERE device_id = :device_id"),
                {"device_id": device_id},
            )

            if result.rowcount == 0:
                raise HTTPException(
                    status_code=404,
                    detail=f"Device '{device_id}' tidak ditemukan",
                )

        return {
            "success": True,
            "device_id": device_id,
            "data_deleted": delete_data,
        }

    except HTTPException:
        raise

    except Exception as e:
        db_error("DELETE DEVICE FAILED", e)


# ============================================================
# RELAY
# ============================================================

@app.post("/api/devices/{device_id}/relay")
def set_relay(device_id: str, body: RelayCommand):
    """
    Simpan perintah relay. ESP32 mengambilnya dari balasan POST data
    berikutnya (paling lama sekitar 5 detik).
    """
    state = body.state.strip().lower()

    if state not in ("on", "off"):
        raise HTTPException(
            status_code=422,
            detail="state harus 'on' atau 'off'",
        )

    try:
        with engine.begin() as connection:
            updated = connection.execute(
                text(
                    """
                    UPDATE devices SET relay_command = :state
                    WHERE device_id = :device_id
                    RETURNING device_id
                    """
                ),
                {"device_id": device_id, "state": state},
            ).first()

            if updated is None:
                raise HTTPException(
                    status_code=404,
                    detail=f"Device '{device_id}' tidak ditemukan",
                )

            device = fetch_device(connection, device_id)

        print(f"RELAY CMD    : {device_id} -> {state}")

        return {"success": True, "data": device}

    except HTTPException:
        raise

    except Exception as e:
        db_error("SET RELAY FAILED", e)


# ============================================================
# MEASUREMENTS
# ============================================================

@app.get("/api/smartplug/latest")
def get_latest_data():
    """10 data terbaru dari semua perangkat."""
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    f"""
                    SELECT {MEASUREMENT_COLUMNS}
                    FROM smartplug_measurements
                    ORDER BY time DESC
                    LIMIT 10
                    """
                )
            ).mappings().all()

        return {
            "success": True,
            "count": len(rows),
            "data": [dict(r) for r in rows],
        }

    except Exception as e:
        db_error("GET LATEST DATA FAILED", e)


@app.get("/api/smartplug/{device_id}")
def get_device_data(device_id: str):
    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    f"""
                    SELECT {MEASUREMENT_COLUMNS}
                    FROM smartplug_measurements
                    WHERE device_id = :device_id
                    ORDER BY time DESC
                    LIMIT 100
                    """
                ),
                {"device_id": device_id},
            ).mappings().all()

        return {
            "success": True,
            "device_id": device_id,
            "count": len(rows),
            "data": [dict(r) for r in rows],
        }

    except Exception as e:
        db_error("GET DEVICE DATA FAILED", e)


@app.get("/api/smartplug/{device_id}/latest")
def get_latest_reading(device_id: str):
    try:
        with engine.connect() as connection:
            row = connection.execute(
                text(
                    f"""
                    SELECT {MEASUREMENT_COLUMNS}
                    FROM smartplug_measurements
                    WHERE device_id = :device_id
                    ORDER BY time DESC
                    LIMIT 1
                    """
                ),
                {"device_id": device_id},
            ).mappings().first()

        # Perangkat baru yang belum mengirim data: kembalikan data kosong, bukan 404
        return {
            "success": True,
            "data": dict(row) if row else None,
        }

    except Exception as e:
        db_error("GET LATEST FAILED", e)


@app.get("/api/smartplug/{device_id}/history")
def get_history(device_id: str, limit: int = 100):

    limit = max(1, min(limit, 1000))

    try:
        with engine.connect() as connection:
            rows = connection.execute(
                text(
                    f"""
                    SELECT {MEASUREMENT_COLUMNS}
                    FROM smartplug_measurements
                    WHERE device_id = :device_id
                    ORDER BY time DESC
                    LIMIT :limit
                    """
                ),
                {"device_id": device_id, "limit": limit},
            ).mappings().all()

        return {
            "success": True,
            "device_id": device_id,
            "count": len(rows),
            "data": [dict(r) for r in rows],
        }

    except Exception as e:
        db_error("GET HISTORY FAILED", e)


@app.get("/api/smartplug/{device_id}/summary")
def get_summary(device_id: str):
    try:
        with engine.connect() as connection:
            row = connection.execute(
                text(
                    """
                    SELECT
                        COUNT(*)                  AS total_readings,
                        AVG(power)                AS average_power,
                        MAX(power)                AS peak_power,
                        MIN(power)                AS minimum_power,
                        AVG(voltage)              AS average_voltage,
                        AVG(current)              AS average_current,
                        AVG(power_factor)         AS average_power_factor,
                        -- energi PZEM bersifat kumulatif: selisih max-min = pemakaian
                        COALESCE(MAX(energy) - MIN(energy), 0) AS total_energy
                    FROM smartplug_measurements
                    WHERE device_id = :device_id
                    """
                ),
                {"device_id": device_id},
            ).mappings().first()

        return {
            "success": True,
            "device_id": device_id,
            "data": dict(row),
        }

    except Exception as e:
        db_error("GET SUMMARY FAILED", e)