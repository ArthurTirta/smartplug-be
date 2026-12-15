# Dokumentasi Sistem AMPERE Smart Plug

> Status dokumen: 1 September 2026  
> Dasar penilaian: source code yang tersedia di workspace. Status implementasi kode tidak otomatis berarti integrasi sudah lulus uji runtime atau hardware.

## 1. Ringkasan Sistem

AMPERE adalah sistem monitoring konsumsi listrik dari smart plug berbasis ESP32. ESP32 mengirim pembacaan listrik ke backend melalui HTTP API. Backend memvalidasi payload, memberi timestamp UTC, lalu menyimpan data ke PostgreSQL. Dashboard web mengambil pembacaan terbaru, riwayat, dan ringkasan untuk ditampilkan.

AI/ML belum ditemukan pada source code yang tersedia. Jadi, kemampuan prediksi, deteksi anomali, rekomendasi hemat energi, atau chatbot belum dapat dianggap sebagai fitur yang sudah diimplementasikan.

## 2. Arsitektur

```mermaid
flowchart LR
    Sensor[Smart Plug / ESP32] -->|HTTP POST JSON| API[FastAPI Backend]
    API -->|SQLAlchemy| DB[(PostgreSQL)]
    Web[React Dashboard] -->|REST GET, polling 5 detik| API
    API -->|JSON response| Web
```

### Alur data

1. ESP32 membaca `voltage`, `current`, `power`, `energy`, `frequency`, dan `power_factor` serta menyertakan `device_id`.
2. ESP32 mengirim JSON ke `POST /api/smartplug/data`.
3. Pydantic memvalidasi tipe payload. Backend menambahkan waktu UTC dan memasukkan data ke tabel `smartplug_measurements`.
4. Dashboard mengambil data perangkat `SP002` dari endpoint latest, history, dan summary.
5. Dashboard memperbarui nilai latest tiap 5 detik. Riwayat dan summary saat ini dimuat saat halaman pertama kali dibuka.

## 3. Spesifikasi Sistem

### Backend

| Bagian | Spesifikasi yang terlihat di kode |
|---|---|
| Bahasa/runtime | Python; versi minimum belum didefinisikan di workspace |
| Web framework | FastAPI |
| Server ASGI | Uvicorn |
| Validasi payload | Pydantic `BaseModel` |
| Akses database | SQLAlchemy Core (`create_engine`, `text`) |
| Database | PostgreSQL, berdasarkan format `DATABASE_URL` yang diharapkan |
| Konfigurasi rahasia | Environment variable `DATABASE_URL`, dimuat melalui `python-dotenv` |
| Tabel | `smartplug_measurements`; schema/migration atau DDL tabel belum tersedia di file yang diperiksa |
| CORS | Mengizinkan origin `http://localhost:5173` |
| Timestamp | Dibuat di backend menggunakan UTC |

### Kontrak payload ESP32

```json
{
  "device_id": "SP002",
  "voltage": 220.0,
  "current": 0.5,
  "power": 110.0,
  "energy": 0.01,
  "frequency": 50.0,
  "power_factor": 0.95
}
```

Semua field selain `device_id` bertipe numerik (`float`). Source belum menetapkan rentang valid atau aturan satuan selain label satuan yang digunakan dashboard/log.

### Struktur data yang dipakai query

| Kolom | Makna/unit yang ditampilkan |
|---|---|
| `time` | Timestamp pengukuran |
| `device_id` | ID perangkat |
| `voltage` | Tegangan, V |
| `current` | Arus, A |
| `power` | Daya, W |
| `energy` | Energi, kWh |
| `frequency` | Frekuensi, Hz |
| `power_factor` | Faktor daya |

Kolom-kolom tersebut diasumsikan sudah ada di database. Pembuatan tabel dan indexing tidak dilakukan oleh aplikasi pada source yang tersedia.

### API yang tersedia

Base URL lokal yang dipakai dashboard: `http://localhost:8000`.

| Method | Path | Fungsi |
|---|---|---|
| `GET` | `/` | Informasi status API |
| `GET` | `/api/smartplug/health` | Memeriksa koneksi database dengan `SELECT 1` |
| `GET` | `/api/smartplug/db-info` | Menampilkan nama database, schema, dan user untuk diagnosis |
| `GET` | `/api/smartplug/check-table` | Memeriksa keberadaan tabel `smartplug_measurements` |
| `POST` | `/api/smartplug/data` | Menerima dan menyimpan pengukuran dari ESP32 |
| `GET` | `/api/smartplug/latest` | Mengambil maksimal 10 pembacaan terbaru dari semua perangkat |
| `GET` | `/api/smartplug/{device_id}` | Mengambil maksimal 100 pembacaan untuk perangkat |
| `GET` | `/api/smartplug/{device_id}/latest` | Mengambil satu pembacaan terbaru perangkat |
| `GET` | `/api/smartplug/{device_id}/history?limit=50` | Mengambil riwayat; nilai limit dibatasi 1 sampai 1000 |
| `GET` | `/api/smartplug/{device_id}/summary` | Menghitung total pembacaan, average/peak/minimum power, dan rata-rata voltage/current/power factor |

Endpoint pengambilan data mengembalikan JSON dengan field `success` dan/atau `data`. Endpoint latest per perangkat mengembalikan HTTP 404 jika perangkat belum mempunyai data. Error database saat insert dikembalikan sebagai HTTP 500.

### Dashboard web

| Bagian | Spesifikasi yang terlihat di kode |
|---|---|
| Framework | React 19 |
| Development/build | Vite 8 |
| Styling | Tailwind CSS 4 dan CSS lokal |
| Visualisasi | Chart.js 4 melalui `react-chartjs-2` |
| Perangkat yang dipilih | `SP002` (konstan di `App.jsx`) |
| Kartu pengukuran | Voltage, current, power, energy, frequency, power factor |
| Grafik | Riwayat konsumsi daya (`power`) terhadap waktu |
| Ringkasan | Average, peak, minimum power, dan total energy |
| Refresh | Latest diminta ulang setiap 5 detik; history dan summary tidak dijadwalkan untuk refresh berkala |
| Status UI | Menampilkan loading, error, nilai terakhir, dan label `Live` |

### Menjalankan secara lokal

Backend dari root project:

```powershell
cd D:\DELTA\web
.\venv\Scripts\Activate.ps1
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

Frontend menggunakan project Vite di `front\my-app`:

```powershell
cd D:\DELTA\web\front\my-app
npm run dev
```

Pastikan PostgreSQL dapat dijangkau dan `DATABASE_URL` sudah diset sebelum backend dijalankan. Jangan menaruh nilai kredensial database di dokumentasi atau source control.

## 4. Progres Implementasi

### Backend & AI Dev

**Backend: fondasi dan API inti sudah ditulis; validasi operasional belum dibuktikan menyeluruh.** Source mencakup koneksi database dari environment, model payload, health/diagnostic endpoints, penerimaan data, query latest/history, dan summary.

**AI/ML: belum diimplementasikan.** Tidak ditemukan model, pipeline data training/inference, endpoint prediksi, maupun dependency AI/ML di source aplikasi yang ditinjau. Bagian “AI Dev” sebaiknya dianggap belum mulai atau belum masuk repository ini, bukan selesai.

Hal yang perlu dituntaskan di backend:

- Tambahkan migration/DDL tabel dan index, atau dokumentasikan provisioning database yang dipakai.
- Tambahkan dependency manifest Python (`requirements.txt` atau `pyproject.toml`) dan tetapkan versi Python.
- Uji koneksi terhadap database target serta alur insert/read dengan perangkat atau payload uji.
- Pertimbangkan validasi rentang sensor, autentikasi perangkat, dan konfigurasi CORS per environment sebelum deployment publik.

### Dashboard & App

**Dashboard: tampilan dan integrasi pengambilan data sudah ditulis, dengan beberapa ketidaksesuaian data dan refresh.** Halaman menampilkan enam metrik, grafik daya, summary, loading/error state, dan polling latest setiap 5 detik.

Catatan implementasi yang berpengaruh:

- UI menampilkan `summary.total_energy`, tetapi endpoint summary backend tidak mengembalikan kolom tersebut. Akibatnya kartu Total Energy akan menampilkan nilai fallback `0`.
- Grafik memakai `history` hasil pemuatan awal dan tidak diminta ulang selama polling. Grafik dapat tertinggal dari nilai latest.
- Label `Live` ditampilkan statis, bukan indikator yang dikaitkan dengan keberhasilan request terbaru.
- `API_URL` ditetapkan ke `localhost`; dashboard yang dibuka dari perangkat lain tidak otomatis terhubung ke komputer backend.
- Fungsi `fetchData` didefinisikan tetapi alur aktif menggunakan fungsi fetch di dalam `useEffect`.

### Integration

**Kontrak API dashboard dan backend sebagian besar cocok; integrasi ESP32, database, dan uji end-to-end belum dapat dikonfirmasi dari source saja.** Endpoint dashboard untuk `{device_id}/latest`, `{device_id}/history`, dan `{device_id}/summary` tersedia di backend. Origin Vite lokal `localhost:5173` juga diizinkan oleh CORS.

| Jalur integrasi | Status berdasarkan workspace |
|---|---|
| Dashboard → endpoint latest/history/summary | Endpoint tersedia dan path sesuai |
| Dashboard → CORS lokal Vite | Origin `http://localhost:5173` diizinkan |
| Dashboard → total energy | Belum cocok: frontend meminta `total_energy`, backend belum menghitung/mengembalikannya |
| ESP32 → endpoint POST | Endpoint dan payload backend tersedia; firmware ESP32 tidak ada di workspace untuk diverifikasi |
| Backend → PostgreSQL | Implementasi koneksi/query tersedia; database hidup dan schema tabel belum diverifikasi di dokumen ini |
| End-to-end hardware ke dashboard | Belum ada bukti uji yang tercatat |

## 5. Risiko dan Prioritas Berikutnya

1. **Pastikan database siap:** buat/verifikasi tabel dan kolom sesuai query aplikasi, lalu jalankan health check.
2. **Samakan summary energi:** tambahkan agregasi yang sesuai di backend atau sesuaikan UI. Pastikan makna `energy` jelas: nilai kumulatif dari meter atau energi yang harus dijumlahkan dari setiap sampel.
3. **Uji alur end-to-end:** kirim payload uji melalui POST, pastikan row masuk ke PostgreSQL, lalu cek latest/history/summary dan tampilan dashboard.
4. **Perbaiki refresh dashboard:** perbarui history/summary berkala bila memang ingin grafik dan ringkasan benar-benar live.
5. **Konfigurasi deployment:** pindahkan URL API/CORS ke konfigurasi environment, batasi origin, dan jangan mengekspos diagnostic database info di deployment publik.
6. **Definisikan scope AI:** tetapkan use case terlebih dahulu (misalnya deteksi anomali daya atau prediksi konsumsi), metrik keberhasilan, kebutuhan data historis, dan cara menyajikan hasil sebelum membangun model.

## 6. Batasan Penilaian

Dokumentasi ini merangkum source code yang tersedia. Ia tidak menyatakan bahwa PostgreSQL sedang aktif, table sudah dibuat, ESP32 telah mengirim data, aplikasi telah dideploy, atau endpoint telah lulus tes. Repository yang diperiksa belum menyertakan source firmware ESP32, skema/migration database, automated tests, maupun implementasi AI/ML.


Training LSTM & Isolation Forest

(venv) PS D:\DELTA\web\backend> & 'd:\DELTA\web\venv\Scripts\python.exe' 'd:\DELTA\web\backend\train_and_evaluate.py'
============================================================
MELATIH ISOLATION FOREST (7 hari data normal)
============================================================
Selesai dalam 3.5 detik
Meta: {'trained_at': '2026-12-14T05:43:09.500562+00:00', 'n_samples': 120960, 'contamination': 0.01, 'flagged_in_training': 1210, 'features': ['voltage', 'current', 'power', 'frequency', 'power_factor'], 'data_from': '2026-12-06T00:00:00+00:00', 'data_to': '2026-12-12T23:59:55+00:00'}

Menguji terhadap test_day8_anomalies.csv (yang sudah dilabeli)...

Confusion matrix (threshold bawaan model, contamination=0.01):
  TP=3682  FP=183
  FN=86  TN=13329

Precision : 95.3%   (target spesifikasi: > 85%)
Recall    : 97.7%
F1-score  : 0.965
  -> Voltage sag     : 61/144 baris terdeteksi (42%)
  -> Stuck load      : 24/24 baris terdeteksi (100%)
  -> Phantom spike   : 24/24 baris terdeteksi (100%)

============================================================
MELATIH LSTM (hari 1-6, hari ke-7 DISISIHKAN untuk evaluasi)
============================================================
Selesai dalam 104.6 detik
Meta: {'trained_at': '2026-12-14T05:44:54.429123+00:00', 'n_samples': 103680, 'n_windows': 103639, 'epochs_run': 29, 'window': 30, 'horizon': 12, 'val_mae_w': 0.041, 'baseline_mae_w': 0.047, 'data_from': '2026-12-06T00:00:00+00:00', 'data_to': '2026-12-11T23:59:55+00:00'}

Mengevaluasi rolling forecast pada hari ke-7 (data belum pernah dilihat model)...
Selesai dalam 0.3 detik, 411 blok forecast dievaluasi

MAE  (semua kondisi, termasuk idle) : 0.035 W
MAPE (hanya saat ada beban > 1W)     : 4.3%   (target spesifikasi: < 15%)
Jumlah titik dipakai untuk MAPE       : 384

============================================================
RINGKASAN
============================================================
Isolation Forest -> precision 95.3%, recall 97.7%
LSTM             -> MAPE 4.3% pada data hold-out (belum pernah dilatih)
Model tersimpan di folder 'models/' (MODEL_DIR), siap dipakai ulang lewat ai_routes.py




# Create 180 Day Data