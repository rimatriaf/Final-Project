# Handoff: sisi kode selesai — sisi PPT menyusul

Update 18 Des 2026 (Septian + asisten kode). Baca ini sebelum mengedit deck di Canva.

## Apa yang baru di repo

- `Final Project.ipynb` **Bagian 15 "Eksperimen PCA (Saran Penguji)"**: penjelasan konsep (PCA = extraction, bukan selection), 3 varian (A = FS 13 sekarang; B = FS 13 + PCA; C = PCA menggantikan FS numerik), sel kode yang menampilkan **tabel perbandingan FS vs PCA**, dan markdown verdict. **Pipeline final Bagian 14 tidak berubah** — model final tetap XGBoost tuned @0,5.
- `pca_experiment.py` + `pca_experiment.log`: kode & log run eksperimen (13 menit, protokol identik Bagian 14).
- `pca_experiment_results.csv` (15 run benchmark) + `pca_experiment_final.csv` (PCA winner tuned). **Wajib ada supaya sel Bagian 15 bisa di-run.**
- `slide_pca_experiment.png`: slide PCA 16:9 siap tempel ke Canva (tabel A/B/C + setup + verdict).
- `flowchart_revisi_16x9.png`: flowchart benar (split sebelum imputasi; SMOTENC dipicu class imbalance; loop tuning ke tuning; ada node FS).
- `fs_importance_tahap2.png`: grafik importance Tahap 2 (sudah dipakai slide FS).
- `PPT FINAL PROJECT.pdf`: export lama 15 halaman **+ slide PCA sisipan = 16 halaman** (halaman 12). Ini bahan, bukan deck final.

## Angka kunci (untuk slide & jawaban lisan)

Benchmark accuracy test @0,5:

| Model | A: FS 13 | B: FS+PCA | C: PCA ganti FS |
|---|---|---|---|
| XGBoost | **84,52** | 79,16 | 81,02 |
| RandomForest | 82,33 | 80,10 | 81,65 |
| DecisionTree | 78,59 | 76,78 | 74,94 |
| LogisticRegression | 78,40 | 76,28 | 77,63 |
| KNN | 76,53 | 75,84 | **77,14** |

Final tuned @0,5 (test sekali):
- FS 13 + XGBoost: acc **84,6** | precision 70,8 | recall 53,1 | F1 0,607 | PR-AUC **0,707**
- PCA (C) + RandomForest: acc 82,4 | precision 59,4 | recall **66,8** | F1 0,629 | PR-AUC 0,682
- FP: sekarang 1.393 vs PCA ±2.900 (PCA lebih berani prediksi hujan: 7.139 vs 4.765 hari).

PCA 95% varians: 11 numerik terpilih → 8 komponen (B); 20 kandidat numerik → 11 (C). Kategorikal tetap filter Cramér's V (PCA tidak bisa menyeleksi kategori).

**Verdict tim**: PCA tidak diadopsi — kalah di kriteria tim (akurasi + PR-AUC) dan menghapus interpretability per fitur untuk app; hanya membantu KNN (+0,6 poin). PCA = opsi recall-first / model berbasis jarak di masa depan.

**Jawaban lisan 3 kalimat**: (1) Sudah diuji dua varian, protokol identik. (2) Akurasi & PR-AUC turun di model tree pemenang; interpretasi per fitur hilang padahal app menjelaskan per kolom input. (3) FS supervised dipertahankan; PCA terdokumentasi sebagai opsi recall-first / model jarak (notebook Bagian 15 + slide benchmark).

## Tugas sisi PPT (rekan)

1. **Slide benchmark PCA** sebagai justifikasi "kenapa PCA tidak dipakai": pakai `slide_pca_experiment.png` atau bangun ulang di Canva dari tabel di atas. Posisi: setelah slide model & evaluasi.
2. **Jaga batas 15 slide mentor**: PDF sisipan sekarang 16 halaman. Pilih: (a) lebur slide 11 (kartu Selected Model/Evaluation) ke slide 10, atau (b) slide PCA jadi appendix/backup di luar 15. Rekomendasi: (a).
3. **Update bullet future-work**: "PCA dimensionality reduction tested under identical protocol — supervised FS retained for accuracy, PR-AUC & interpretability (see PCA benchmark slide)."
4. (Opsional) satu kalimat di slide FS: "PCA diuji sebagai alternatif — lihat slide benchmark."
5. **Perbaikan manual yang masih menggantung** (export PDF di repo masih versi 8 Des):
   - Flowchart lama → ganti `flowchart_revisi_16x9.png`, judul "Project Workflow", badge WORKFLOW.
   - Slide kontribusi: isi kontribusi asli Fajar/Wisnu/Reza (sekarang placeholder "Uses historical weather data..."); fix typo Sasti "future selection" → "feature selection"; label Rima → "Data Understanding & Profiling".
   - Badge slide FS → FEATURE SELECTION.
   - Slide cleaning: box atas "1,240 → NaN" → **547 → NaN** (kartu bawah sudah 547).
   - Renumber footer sesuai urutan final; TOC tambah entri Workflow (+ PCA bila masuk deck utama).
6. **Export ulang** deck final (≤15 slide utama) dan timpa `PPT FINAL PROJECT.pdf` di folder ini, lalu commit+push.

## Cara run kode

- Kernel: `.venv` (Python 3.12) — di Jupyter pilih kernel "Python (Rintik .venv 3.12)"; di VS Code pilih interpreter `.venv`.
- Bagian 15 membaca CSV artefak (run detik). Run ulang eksperimen penuh: `.venv\Scripts\python.exe pca_experiment.py` (±13 menit).
- Jangan install imblearn/xgboost ke Python global — versi pinned ada di `.venv` sesuai `requirements.txt`.