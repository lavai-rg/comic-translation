# Riset: Aplikasi Terjemahan Komik/Manga (EN/JA → ID)

Data diambil dari GitHub API dan Hugging Face API. Bintang dan tanggal commit terakhir sesuai saat riset.

## 1. Proyek jadi yang bisa dijadikan basis atau referensi

| Repo | Bintang | Lisensi | Catatan |
|---|---|---|---|
| zyddnys/manga-image-translator | 10.8k | GPL-3.0 | Pipeline lengkap: deteksi teks, OCR, MT, inpainting, typesetting. Mode CLI, web server, dan API. Paling matang. |
| koharu-rs/koharu | 7.2k | Apache-2.0 | Penerjemah manga berbasis Rust, model lokal. Lisensi permisif. |
| dmMaze/BallonsTranslator | 5.4k | GPL-3.0 | GUI desktop dengan editor teks/gambar. Cocok untuk koreksi manual. |
| ogkalu2/comic-translate | 3.1k | Apache-2.0 | Aplikasi desktop Python, mendukung LLM (GPT/Gemini/Claude) dan banyak bahasa. Lisensi permisif. |
| meangrinch/MangaTranslator | 409 | Apache-2.0 | Berbasis LLM, ada web UI. |
| kha-white/manga-ocr | 2.9k | Apache-2.0 | OCR Jepang khusus manga (teks vertikal, furigana). |
| kha-white/mokuro | 1.8k | GPL-3.0 | OCR manga ke HTML reader dengan teks yang bisa dipilih. |
| ciromattia/kcc | 6.3k | ISC | Konversi CBZ/PDF/EPUB untuk e-reader. Referensi penanganan format. |
| manga4indo/translator, zycolucy-coder/mangaloka-ai | 0 | none | Sudah menargetkan bahasa Indonesia, tetapi kecil dan tanpa lisensi. Hanya untuk dilihat, jangan dipakai. |

## 2. Model Hugging Face

| Tugas | Model | Lisensi |
|---|---|---|
| Deteksi balon dan teks | ogkalu/comic-text-and-bubble-detector (RT-DETRv2, 83k unduhan) | Apache-2.0 |
| Segmentasi/mask teks | TareHimself/comic-text-mask | MIT |
| Deteksi panel + balon (segmentasi) | ShadowB/Manga109-panel-balloon-text-yolov26-segmentation | MIT |
| OCR Jepang | kha-white/manga-ocr-base (184k unduhan) | Apache-2.0 |
| OCR Jepang (VLM) | jzhang533/PaddleOCR-VL-For-Manga | Apache-2.0 |
| OCR Inggris | PaddleOCR atau Tesseract (font komik bisa kurang akurat, uji dulu) | Apache-2.0 |
| Terjemahan JA/EN→ID | LLM (Gemini/GPT/Claude via API) atau lokal: Qwen2.5/Qwen3 instruct, NLLB-200 (`facebook/nllb-200-distilled-600M`, CC-BY-NC), `Helsinki-NLP/opus-mt-en-id` | bervariasi |
| Inpainting (hapus teks) | LaMa (Apache-2.0), AOT-GAN | |

Catatan: NLLB dan beberapa model lain non-komersial. Cek lisensi sebelum dipakai di produk komersial.

## 3. Penanganan format input

| Format | Cara | Catatan lisensi |
|---|---|---|
| Gambar (JPG/PNG/WebP) | Pillow/OpenCV | |
| CBZ / EPUB | `zipfile` (EPUB: ambil gambar dari OPF spine) | |
| CBR | `rarfile` + `unrar`, atau `bsdtar` (libarchive) | `unrar` berlisensi tidak bebas, `bsdtar` lebih aman |
| PDF | `pypdfium2` (render halaman ke gambar) | PyMuPDF AGPL, hindari kecuali proyek ikut AGPL |
| DjVu | `ddjvu` dari djvulibre, dipanggil sebagai subprocess | GPL, subprocess menghindari penularan lisensi |
| Output | CBZ, PDF (img2pdf), EPUB fixed-layout | |

## 4. Reddit/forum

Reddit dan forum tidak bisa diakses dari sandbox ini, jadi belum saya telusuri. Rujukan umum dari komunitas biasanya mengarah ke repo di atas (manga-image-translator, BallonsTranslator, comic-translate). Kalau Anda punya thread tertentu, kirim tautannya.

## 5. Arsitektur yang diusulkan

```
input (raw/scan/pdf/epub/cbr/djvu/cbz)
  → extractor (registry per format) → daftar halaman (gambar)
  → deteksi balon/teks (ogkalu RT-DETR)
  → OCR (JA: manga-ocr; EN: PaddleOCR)
  → pengelompokan teks per balon + urutan baca (JA kanan→kiri)
  → terjemah ke ID (LLM dengan konteks halaman + glosarium)
  → hapus teks (mask + LaMa inpainting)
  → typesetting teks Indonesia (font komik, fit ke balon)
  → exporter (registry: CBZ/PDF/EPUB/folder gambar)
```

Format input, mesin OCR, mesin terjemah, dan exporter dibuat sebagai registry plugin supaya mudah ditambah.

## 6. Keputusan yang perlu dari Anda

1. **Basis kode.** (a) Bangun sendiri dengan komponen di atas, lisensi bebas. (b) Fork comic-translate atau Koharu (Apache-2.0) lalu tambah bahasa Indonesia dan format DjVu/CBR. (c) Fork manga-image-translator (GPL-3.0, aplikasi turunan juga harus GPL). Saya sarankan (b) atau (a) untuk kecepatan dan lisensi.
2. **Mesin terjemah.** API LLM (kualitas terbaik, berbayar) atau model lokal (gratis, butuh GPU).
3. **Bentuk aplikasi.** Web (FastAPI + frontend), desktop, atau CLI dulu.
4. **Perangkat keras.** Ada GPU atau hanya CPU?
5. **Penggunaan.** Pribadi atau komersial. Ini menentukan model dan lisensi yang boleh dipakai. Pastikan juga hak atas komik yang diterjemahkan.
