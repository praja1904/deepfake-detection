# Deepfake Video Detection

Proyek ini mengembangkan model deteksi video deepfake dengan menggabungkan **spatial-temporal attention** dan **analisis domain frekuensi**. Model mengklasifikasikan video menjadi `real` atau `fake`.

## Fitur

- Membaca video `.mp4` dari folder kelas `real` dan `fake`.
- Mengambil sejumlah frame yang tersebar merata dari tiap video.
- Mengekstrak fitur visual menggunakan ResNet18 pralatih.
- Menggunakan spatial attention dan Transformer untuk pemrosesan fitur antar-frame.
- Mengolah fitur frekuensi spasial dan temporal menggunakan FFT.
- Menggabungkan fitur attention dan frekuensi untuk klasifikasi.
- Menghitung accuracy, precision, recall, F1-score, dan ROC-AUC.

## Struktur proyek

```text
deepfake-detection/
├── config.py
├── dataset.py
├── evaluate.py
├── train.py
├── utils.py
├── models/
│   ├── frequency_module.py
│   ├── integrated_model.py
│   └── spatial_temporal_attention.py
├── data/
│   ├── real/
│   │   └── *.mp4
│   └── fake/
│       └── *.mp4
└── checkpoints/
```

Setiap video diberi label berdasarkan foldernya: video di `data/real` berlabel `0`, sedangkan video di `data/fake` berlabel `1`.

Video dataset dan checkpoint model tidak disertakan di repository. Dataset harus disiapkan secara lokal sesuai struktur di atas; checkpoint akan dibuat setelah training. Folder `data/` dan `checkpoints/` diabaikan oleh Git untuk mencegah pengunggahan data video dan file model berukuran besar.

## Persyaratan

- Python yang kompatibel dengan versi PyTorch dan paket di `requirements.txt`
- OpenCV untuk membaca video
- GPU NVIDIA dan driver yang sesuai jika ingin menggunakan CUDA; CPU juga dapat digunakan, tetapi training video mungkin lebih lambat

## Instalasi

Buka PowerShell di folder proyek, lalu buat dan aktifkan virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Jika PowerShell menolak aktivasi virtual environment, jalankan perintah berikut pada terminal tersebut, lalu aktifkan kembali:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### Menggunakan GPU NVIDIA

PyTorch harus terpasang dengan build CUDA yang sesuai. Pilih **Windows**, **Pip**, **Python**, dan versi CUDA yang cocok di [halaman instalasi PyTorch](https://pytorch.org/get-started/locally/), lalu jalankan perintah yang dihasilkan pada virtual environment proyek.

Verifikasi instalasi:

```powershell
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA build:', torch.version.cuda); print('CUDA tersedia:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'tidak terdeteksi')"
```

Jika `CUDA tersedia` bernilai `False`, training akan menggunakan CPU. CUDA memerlukan GPU NVIDIA dan driver yang sesuai; menginstal build CUDA saja tidak menyediakan GPU pada komputer.

## Menjalankan training

Untuk melatih model terintegrasi yang sesuai dengan topik proyek:

```powershell
python train.py --model integrated
```

Untuk melatih model spatial-temporal attention sebagai baseline:

```powershell
python train.py --model baseline
```

Tanpa argumen `--model`, program menggunakan `baseline`. Model terbaik berdasarkan F1-score validation disimpan ke:

- `checkpoints/integrated_best.pth`
- `checkpoints/baseline_best.pth`

Parameter seperti jumlah frame, ukuran frame, batch size, epoch, learning rate, rasio split, dan lokasi dataset dapat diubah di `config.py`. Nilai default mencakup 8 frame per video, ukuran 224 × 224, batch size 2, dan 10 epoch.

## Menjalankan evaluasi

Evaluasi model terintegrasi:

```powershell
python evaluate.py --model integrated --ckpt checkpoints/integrated_best.pth
```

Evaluasi baseline:

```powershell
python evaluate.py --model baseline --ckpt checkpoints/baseline_best.pth
```

## Ringkasan arsitektur

### Spatial-temporal attention

Setiap frame diproses oleh ResNet18. Spatial attention memberi bobot pada peta fitur spasial, kemudian fitur antar-frame diproses menggunakan Transformer dan dirata-ratakan sebelum klasifikasi.

### Frequency domain

Cabang frekuensi menggunakan FFT 2D pada hingga empat frame yang dipilih merata dan memproses magnitudo serta fase frekuensinya. Cabang ini juga menghitung FFT temporal dari rata-rata nilai RGB per frame.

### Integrasi

Pada model `integrated`, fitur spatial-temporal dan fitur frekuensi digabungkan sebelum lapisan klasifikasi akhir.

## Catatan evaluasi

Training membagi file video secara terstratifikasi menjadi 70% training, 15% validation, dan 15% test dengan seed tetap. Test set tidak digunakan saat training; `evaluate.py` hanya mengevaluasi test set. Kedua model menggunakan pembagian yang sama selama urutan file dan konfigurasi seed tetap.

Pembagian saat ini dilakukan berdasarkan file karena dataset belum menyediakan identitas sumber video. Jika beberapa file merupakan variasi atau hasil manipulasi dari video sumber yang sama, file terkait masih dapat masuk ke split berbeda. Untuk mencegah kebocoran data pada pelaporan penelitian, siapkan identitas sumber video dan lakukan pembagian berdasarkan sumber sebelum augmentasi. Split file-level saat ini belum menjamin test set independen dari sumber video.

## Catatan performa

Dataset memilih frame secara merata melalui OpenCV tanpa menyimpan seluruh frame video ke memori. Nilai frame 0–1 dinormalisasi dengan statistik ImageNet sebelum masuk ke ResNet18 pralatih; cabang frekuensi tetap menerima nilai frame 0–1. Video yang tidak dapat dibuka atau tidak memiliki frame akan menghasilkan error yang menyebutkan path video, bukan diam-diam diganti dengan frame hitam. Karena preprocessing berubah, checkpoint dari training sebelumnya perlu dilatih ulang sebelum dievaluasi dengan versi kode ini. Untuk training berulang, menyimpan frame terpilih ke cache masih dapat mempercepat pemuatan data.
