# Modul & Tugas Praktikum: Parameter-Efficient Fine-Tuning (PEFT) dengan LoRA

Repository ini berisi materi praktikum dan template tugas mandiri mengenai penerapan **Low-Rank Adaptation (LoRA)** untuk melakukan *fine-tuning* pada *Foundation Model* menggunakan pustaka Hugging Face (`transformers` dan `peft`).

---

## Struktur Repository

```text
├── Praktikum_LoRA_FineTuning_Sentiment_Analysis.ipynb   # Modul praktikum utama (guided lab)
├── Tugas_Eksplorasi_PEFT_LoRA.ipynb                     # Template notebook tugas mandiri mahasiswa
└── README.md                                            # Dokumentasi repository
```

---

## 1. Modul Praktikum (`Praktikum_LoRA_FineTuning_Sentiment_Analysis.ipynb`)

Modul utama membahas studi kasus **Analisis Sentimen Ulasan Produk** menggunakan *Foundation Model* `indobenchmark/indobert-base-p1` dengan injeksi adapter LoRA pada lapisan atensi (`query`, `value`).

### Cakupan Eksperimen Modul:
1. **Inspeksi Efisiensi Parameter:** Perbandingan total parameter *Foundation Model* vs *trainable parameters* LoRA (<1% parameter dilatih).
2. **Percobaan 1 — Variasi Jumlah Data Latih (`40`, `160`, `480` sampel):** Mengamati pengaruh skala dataset terhadap akurasi validasi dan waktu eksekusi.
3. **Percobaan 2 — Variasi Jumlah Epoch (`2`, `5`, `12` epoch):** Menganalisis dinamika konvergensi (*underfitting* vs *optimal fit*) dan deteksi *overfitting* melalui kurva *Training Loss vs Validation Loss*.

---

## 2. Tugas Praktikum (`Tugas_Eksplorasi_PEFT_LoRA.ipynb`)

Notebook tugas mandiri dirancang agar mahasiswa mengeksplorasi kapabilitas PEFT di luar skenario dasar modul menggunakan dataset publik dari **Hugging Face Hub** (minimal 500 sampel).

### Alur Pengerjaan Tugas:
* **Langkah 1 — Pemilihan Skenario Eksplorasi:**
  * **Opsi A (*Cross-Lingual*):** Melatih model multibahasa (`xlm-roberta-base`) dengan LoRA pada data Bahasa Inggris, lalu menguji *zero-shot transfer* pada data Bahasa Indonesia.
  * **Opsi B (*Multi-Label Classification*):** Klasifikasi teks dengan lebih dari satu label secara bersamaan (`problem_type="multi_label_classification"`).
  * **Opsi C (*Question Answering*):** Ekstraksi jawaban langsung dari teks bacaan (`TaskType.QUESTION_ANS`).
* **Langkah 2 — Eksperimen Arsitektur & Metode PEFT:**
  * Perbandingan `target_modules`: lapisan atensi (`query`, `value`) vs kombinasi dengan *feed-forward* (`intermediate.dense`, `output.dense`).
  * Perbandingan `LoraConfig` dengan metode PEFT alternatif (`IA3Config` atau `PromptTuningConfig`).
* **Langkah 3 — Manajemen & Toggle Adapter:**
  * Menyimpan dan memuat ulang adapter menggunakan `PeftModel.from_pretrained()`.
  * Membandingkan hasil inferensi 5 kalimat uji saat `enable_adapter()` vs `disable_adapter()`.
* **Langkah 4 — Refleksi Analisis:** Evaluasi kritis mengenai temuan eksperimen dan batasan penggunaan LoRA.

---

## Prasyarat & Cara Menjalankan

### Lingkungan Komputasi
* **Google Colab (Direkomendasikan):** Aktifkan akselerator GPU melalui menu `Runtime > Change runtime type > T4 GPU`.
* **Lokal (Windows/Linux):** Python 3.10+ dengan GPU NVIDIA CUDA terkonfigurasi.

### Instalasi Dependensi
Jalankan sel instalasi di awal notebook atau pasang paket berikut secara manual:

```bash
pip install transformers datasets peft accelerate evaluate scikit-learn matplotlib seaborn pandas
```

---

## Ketentuan Pengumpulan Tugas (Untuk Mahasiswa)
1. Kerjakan seluruh kode dan jawaban analisis langsung di dalam file `Tugas_Eksplorasi_PEFT_LoRA.ipynb`.
2. Pastikan seluruh sel kode sudah dijalankan (*executed*) sehingga output tabel, metrik evaluasi, dan hasil perbandingan terlihat jelas.
3. Simpan file dengan format penamaan sesuai instruksi asisten/dosen pengampu sebelum diunggah.
