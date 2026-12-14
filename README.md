# UAS Machine Learning — Heart Disease Cleveland

Aplikasi Streamlit untuk EDA, pemeriksaan kualitas data, preprocessing, klasifikasi biner, evaluasi metrik, dan simulasi prediksi.

## Identitas
- Nama: Krisna Irawan Saputra
- NIM: 241011400791
- Kelompok: Regu Tulip
- Dataset: Heart Disease (Cleveland), UCI

## Isi aplikasi
1. Ringkasan dataset dan preview data.
2. EDA: distribusi target, histogram usia, statistik deskriptif, distribusi fitur, correlation heatmap.
3. Kualitas data: missing values, duplikasi, dan outlier IQR.
4. Model: Logistic Regression, Random Forest, Decision Tree, KNN, dan SVM.
5. Evaluasi: Accuracy, Precision, Recall, F1-Score, Confusion Matrix, Classification Report, dan ROC-AUC/ROC Curve.
6. Form simulasi prediksi untuk satu baris input.

## Menjalankan di komputer
1. Install Python 3.10 atau lebih baru.
2. Buka terminal di folder proyek.
3. Jalankan `pip install -r requirements.txt`.
4. Jalankan `streamlit run app.py`.
5. Buka alamat lokal yang ditampilkan Streamlit (biasanya http://localhost:8501).

Dataset default dibaca dari salinan CSV publik di GitHub. Koneksi internet diperlukan saat aplikasi pertama kali memuat data. Alternatifnya, unggah CSV Cleveland melalui sidebar. Format yang dibutuhkan adalah 14 kolom: 13 fitur klinis dan `target`.

## Deploy gratis ke Streamlit Community Cloud
1. Buat akun/login ke GitHub dan Streamlit Community Cloud.
2. Buat repository GitHub baru, misalnya `uas-heart-disease-cleveland`.
3. Upload `app.py`, `requirements.txt`, dan `README.md` ke repository.
4. Buka https://share.streamlit.io/ lalu pilih **Create app**.
5. Pilih repository, branch `main`, dan file utama `app.py`.
6. Klik **Deploy**. Tunggu proses build selesai; aplikasi akan memperoleh URL publik `*.streamlit.app`.
7. Jika ada perubahan kode, commit/push ulang ke GitHub; Streamlit Cloud akan memperbarui aplikasi.

## Catatan dataset dan target
Dataset Cleveland asli memiliki target `num` bernilai 0–4. Untuk tugas klasifikasi biner, aplikasi mengubah nilai 0 menjadi kelas 0 (tidak ada penyakit) dan nilai 1–4 menjadi kelas 1 (ada penyakit). Nilai `?` dibaca sebagai missing value. Kolom kategorikal diimputasi dengan modus dan di-one-hot encode; fitur numerik diimputasi median dan distandarisasi. Seluruh preprocessing berada di dalam Pipeline dan di-fit hanya pada data training.

## Sumber
UCI Machine Learning Repository, Heart Disease: https://archive.ics.uci.edu/dataset/45/heart+disease

Salinan CSV publik yang digunakan sebagai sumber muat otomatis: https://raw.githubusercontent.com/Ruohan-Yang/Heart-Disease-Data-Set/main/processed.cleveland.csv

**Peringatan:** aplikasi ini dibuat untuk pembelajaran Machine Learning, bukan perangkat medis atau alat diagnosis.
