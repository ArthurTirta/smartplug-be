(venv) PS D:\DELTA\web> & 'd:\DELTA\web\venv\Scripts\python.exe' 'd:\DELTA\web\backend\data\generate_synthetic_dataset.py'
============================================================
ANALISIS DATA SUMBER: D:\DELTA\web\backend\data\source_final_smartplug_measurements_rows.csv
============================================================
Jumlah baris          : 1915
Rentang waktu         : 2026-12-11 02:02:22.719421+00:00 -> 2026-12-11 04:55:28.870898+00:00
Durasi sesi           : 173.1 menit
Interval median       : 4.99 detik (variasi wajar jaringan WiFi)

Statistik per kolom:
        voltage   current     power  frequency  power_factor
count  1915.000  1915.000  1915.000   1915.000      1915.000
mean    229.905     0.104    11.019     50.059         0.458
std       1.273     0.020     2.693      0.115         0.029
min     228.000     0.047     4.900     49.600         0.410
25%     228.600     0.103    10.700     50.000         0.440
50%     229.700     0.107    10.900     50.100         0.450
75%     231.200     0.110    11.400     50.100         0.470
max     231.900     0.151    18.600     50.300         0.550

Bentuk kurva daya (rata-rata tiap 10% durasi sesi):
0    10.76
1    10.84
2    10.92
3    11.01
4    11.12
5    11.36
6    14.25
7    14.31
8     8.63
9     6.22
-> Pola: daya naik dari ~10.7W menjadi puncak ~14.3W (fase constant-current),
   lalu melandai ke ~6-9W di akhir sesi (fase constant-voltage/trickle saat
   baterai mendekati 100%). Pola inilah yang direplikasi di data sintetis.

Energy delta sesi asli: 0.0320 kWh
============================================================

Membuat 7 hari data normal...
  Hari 1: charging 7.75-9.61 jam, energy akhir hari = 0.0202 kWh
  Hari 2: charging 7.63-9.93 jam, energy akhir hari = 0.0452 kWh
  Hari 3: charging 7.84-9.36 jam, energy akhir hari = 0.0617 kWh
  Hari 4: charging 8.47-10.23 jam, energy akhir hari = 0.0809 kWh
  Hari 5: charging 7.76-9.83 jam, energy akhir hari = 0.1034 kWh
  Hari 6: charging 8.30-10.14 jam, energy akhir hari = 0.1235 kWh
  Hari 7: charging 7.53-9.43 jam, energy akhir hari = 0.1442 kWh

Membuat hari ke-8 (uji anomali)...

============================================================
VALIDASI OUTPUT
============================================================

[TRAIN (7 hari)]
  Total baris            : 120960
  Interval tepat 5 detik, tanpa celah : True
  Rata-rata voltage      : 229.69 V
  Energy monoton naik    : True
  Deviasi maks power vs V*I*PF : 0.2300 W (akibat pembulatan)

[TEST (hari ke-8)]
  Total baris            : 17280
  Interval tepat 5 detik, tanpa celah : True
  Rata-rata voltage      : 229.37 V
  Energy monoton naik    : True
  Deviasi maks power vs V*I*PF : 0.5300 W (akibat pembulatan)

Total konsumsi energy 7 hari normal : 0.1442 kWh
Konsumsi energy per hari (delta):
  Hari 1: 0.0202 kWh
  Hari 2: 0.0250 kWh
  Hari 3: 0.0165 kWh
  Hari 4: 0.0191 kWh
  Hari 5: 0.0225 kWh
  Hari 6: 0.0201 kWh
  Hari 7: 0.0208 kWh

Total baris anomali di hari ke-8 : 3768 dari 17280
Rincian skenario anomali:
  a) Voltage Sag     : 144 baris
  b) Stuck Load (5 jam) : 3600 baris
  c) Phantom Spike   : 24 baris

File tersimpan:
  train_7days_normal.csv
  test_day8_anomalies.csv
============================================================