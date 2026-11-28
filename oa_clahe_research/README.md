# Analisis Pengaruh Parameter CLAHE terhadap Klasifikasi Tingkat Keparahan Osteoartritis Lutut

[Notebook penelitian](penelitian_oa_clahe_full_code.ipynb) membandingkan B0 dengan CLAHE pada clip limit 1, 2, 3 dan 5. Tile grid dipertahankan pada 8 × 8. Model EfficientNet-B0 mengklasifikasikan grade Kellgren–Lawrence (KL) 0–4. [Spesifikasi penelitian](PRD.md)

## Menyiapkan lingkungan dan data

Buka folder `oa_clahe_research` di VS Code dan gunakan Python 3.12–3.14. Di notebook, pilih **Select Kernel → OA CLAHE Research (.venv)** jika terdaftar. Di bagian **Python Environments**, pilih interpreter `.venv\Scripts\python.exe` dari folder proyek. Sel pertama menampilkan path interpreter yang sedang digunakan. [Pemilihan kernel di VS Code](https://code.visualstudio.com/docs/datascience/jupyter-kernel-management)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Untuk menampilkan nama kernel proyek di pemilih Jupyter saat menyiapkan `.venv` baru, daftarkan kernel dengan perintah berikut.

```powershell
.\.venv\Scripts\python.exe -m ipykernel install --user --name oa-clahe-research --display-name "OA CLAHE Research (.venv)"
```

Untuk menjalankan CUDA pada Windows dengan driver yang mendukung CUDA 12.8, pasang build berikut pada `.venv`. Jalankan kembali `install -r requirements.txt` jika ini instalasi baru.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.9.0+cu128 torchvision==0.24.0+cu128 --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

`requirements.txt` memuat dependensi langsung. `environment-lock.txt` mencatat versi aktual lingkungan CPU yang digunakan untuk verifikasi. Versi perangkat dan paket juga dicatat untuk setiap eksperimen. [Pasangan versi dan pilihan CUDA dari PyTorch](https://pytorch.org/get-started/previous-versions/#v290)

Ekstrak arsip Kaggle dengan `train`, `val`, `test`, dan `auto_test` langsung di bawah `aset_penelitian/dataset/raw/`. Folder grade bernama `0` sampai `4`, misalnya `aset_penelitian/dataset/raw/train/0/`. Arsip yang tercatat berukuran 213.819.666 byte dan memiliki SHA-256 di [download.json](aset_penelitian/dataset/download.json). Arsip sumber pada workspace ini diekstrak dari `../Dataset/archive.zip` relatif terhadap folder `Source-Code`. [Distribusi Kaggle](https://www.kaggle.com/datasets/shashwatwork/knee-osteoarthritis-dataset-with-severity)

Distribusi Kaggle oleh Shashwat Tiwari adalah versi 1 dengan lisensi CC BY 4.0. Rilis sumber Pingjun Chen versi 1 juga mencantumkan CC BY 4.0. [Metadata Kaggle](https://www.kaggle.com/api/v1/datasets/view/shashwatwork/knee-osteoarthritis-dataset-with-severity) · [Rilis Mendeley Data](https://data.mendeley.com/datasets/56rmx5bjcr/1)

Pilot dan final memerlukan bobot `IMAGENET1K_V1`. Unduhan pertama disimpan di `aset_penelitian/bobot/hub/checkpoints/`. Untuk kernel tanpa jaringan, siapkan berkas `efficientnet_b0_rwightman-7f5810bc.pth` di direktori tersebut. SHA-256 berkas resmi adalah `7f5810bc96def8f7552d5b7e68d53c4786f81167d28291b21c0d90e1fca14934`. [Bobot resmi EfficientNet-B0](https://download.pytorch.org/models/efficientnet_b0_rwightman-7f5810bc.pth)

## Menjalankan notebook

Ubah `mode` di [config.json](config.json), mulai ulang kernel, lalu pilih **Run All**. `device` menerima `auto`, `cpu` atau `cuda`. Gunakan `cuda` jika pelatihan harus berhenti ketika CUDA tidak tersedia. `num_workers` bernilai `0` secara bawaan untuk kernel notebook Windows.

| Mode | Alur | Lokasi hasil |
|---|---|---|
| `preview` | Audit data, manifest terkunci, visual prapemrosesan tiap grade | `hasil/audit_terstruktur/` |
| `pilot` | Lima skenario pada seed 42 dan subset train/val berstrata secara bawaan | `hasil/runs_terstruktur/pilot/pilot-<id>/` |
| `final` | Lima skenario × seed 42, 123, 2026, lalu evaluasi skenario terpilih pada test | `hasil/runs_terstruktur/final/final-<id>/` |

Konfigurasi bawaan memakai `pilot` agar **Run All** menampilkan hasil percobaan dari awal sampai akhir. Bagian 07 menampilkan pengaruh CLAHE sebagai delta macro-F1 validasi terhadap B0. Bagian 09 menampilkan contoh citra dengan grade aktual, grade prediksi CNN, probabilitas KL 0–4, dan matriks kebingungan. Pada `pilot`, contoh berasal dari validasi. Pada `final`, contoh berasal dari test untuk skenario terpilih.

### Memulai mode final pada RTX 3050

Pada komputer ini, buka pemilih kernel di pojok kanan atas notebook. Pilih **Select Another Kernel → Jupyter Kernel… → OA CLAHE Research (GPU RTX 3050)**. Jika nama kernel belum muncul, jalankan **Developer: Reload Window** dari Command Palette lalu buka pemilih kernel kembali. Kernel terdaftar ini menggunakan lingkungan CUDA `sdenv` dengan PyTorch 2.5.1+cu121. Atur `"mode": "final"` dan `"device": "cuda"` di `config.json`. Bagian 01 harus menampilkan `sdenv\python.exe` dan `cuda:0 (NVIDIA GeForce RTX 3050 Laptop GPU)` sebelum menjalankan **Run All**. Versi paket dan GPU dicatat bersama hasil eksperimen.

Jika tab masih memakai kernel CPU saat konfigurasi meminta CUDA, bagian 01 membuka sesi pada kernel GPU terdaftar. Bagian 02–09 berjalan dalam sesi itu dan menampilkan hasil di tab yang sama. Baris `Interpreter eksperimen` menunjukkan proses yang menjalankan model.

Mode final memakai seluruh 5.778 citra train dan 826 citra validasi untuk tiap pasangan skenario–seed. Setelah 15 pasangan selesai, bagian 07 memilih satu skenario dari validasi. Bagian 08 menguji tiga checkpoint skenario tersebut pada 1.656 citra test.

Path hasil pada tabel relatif terhadap `aset_penelitian/`. Jika pelatihan terputus, jalankan kembali dengan konfigurasi dan kernel yang sama. Run lengkap hanya digunakan kembali setelah metadata dan hash artefak diverifikasi. Run yang terputus diulang dari awal.

Audit, visual, dan tabel dari tahap awal tersimpan di [arsip awal](aset_penelitian/hasil/arsip_awal/). Lima folder pilot terdahulu tetap dapat dibaca di lokasi asalnya di `hasil/runs_terstruktur/pilot/`.

## Meninjau audit dan manifest

- `inventory.csv`, `corrupt.csv`, `invalid_labels.csv`, `duplicates.csv` dan `audit.json` mencatat kandidat, keputusan dan jumlah sebelum/sesudah. `auto_test` diaudit untuk rekonsiliasi dan dikecualikan dari eksperimen.
- `manifest.csv` memuat semua kandidat, status inklusi dan alasannya. `manifest.lock.json` mengikat manifest ke sumber dan konfigurasi audit. Split asal dipakai jika lulus pemeriksaan kelompok, cakupan kelas dan toleransi rasio. Jika perlu, split dibangun ulang per kelompok dengan seed tetap.
- Pola nama berkas dapat memperkirakan ID pasien, dengan keterbatasan yang dicatat di audit. Untuk ID terverifikasi, atur `audit.patient_metadata` ke CSV berkolom `relative_path,patient_id` dengan kolom opsional `orientation`.
- Tinjau pasangan meragukan di `duplicates.csv`. Bila ada keputusan manual, atur `audit.duplicate_review` ke CSV berkolom `relative_path_a,relative_path_b,decision,reason`. Gunakan `duplicate` untuk salinan yang sama, `group` untuk menahan pasangan di subset yang sama, atau `distinct` untuk dua citra terpisah. Perubahan keputusan mengubah kunci audit dan dapat mengubah manifest.

## Menelusuri angka untuk paper

- `experiment.json` dan `experiment_samples.csv` menyimpan konfigurasi efektif, versi perangkat, hash, dan daftar sampel. Setiap run menyimpan `history.csv`, `best.pt`, `status.json` dan `val/predictions.csv`.
- `validation_comparison.csv` berisi satu baris per pasangan. `validation_summary.csv` menyimpan rerata dan simpangan baku sampel. `validation_delta.csv` memuat selisih macro-F1 tiap CLAHE terhadap B0 pada seed yang sama.
- `selection.json` membekukan skenario dan tiga checkpoint dari validasi. Setelah itu, `test_summary.csv` dan `test_aggregate.csv` merangkum test. `per_class.csv` dan `test_per_class_aggregate.csv` merinci kinerja per grade. Matriks kebingungan per seed memakai baris aktual dan kolom prediksi dalam urutan KL 0–4.
- Simpangan baku antar-seed menggambarkan variasi pelatihan pada satu split. Gunakan perbandingan validasi untuk membahas perubahan akibat clip limit dan tabel test untuk melaporkan kinerja skenario terpilih.
