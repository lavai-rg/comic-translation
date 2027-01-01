# mangatl: penerjemah komik/manga ke bahasa Indonesia

Aplikasi baris perintah (CLI) yang menerjemahkan teks balon komik dan manga dari bahasa Inggris atau Jepang ke bahasa Indonesia. Aplikasi ini mendeteksi balon, membaca teksnya (OCR), menerjemahkan dengan LLM, menghapus teks asli, lalu menulis terjemahannya di balon.

## Format

| Masukan | Catatan |
|---|---|
| Folder gambar (JPG/PNG/WebP), CBZ/ZIP | Tanpa program tambahan |
| PDF | Tanpa program tambahan |
| CBR/RAR, CB7/7z | Butuh [7-Zip](https://www.7-zip.org) |
| EPUB | Komik fixed-layout, urutan mengikuti spine |
| DjVu | Butuh [DjVuLibre](https://djvu.sourceforge.net) (`ddjvu` dan `djvused`) |

Keluaran: `cbz` (bawaan) atau `folder` berisi JPEG.

## Instalasi di Windows (Command Prompt)

Butuh Python 3.11 atau lebih baru (`py --version`).

```bat
git clone https://github.com/lavai-rg/comic-translation.git
cd comic-translation
py -m venv .venv
.venv\Scripts\activate
pip install -e .
```

Untuk OCR Jepang lokal (gratis, tanpa API), pasang manga-ocr. Paket ini menarik torch dan transformers, total sekitar 1,5 GB:

```bat
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[local-ocr]"
```

Model OCR (sekitar 450 MB) diunduh sekali dari Hugging Face saat pertama dipakai.

Untuk CBR, pasang 7-Zip. Lokasi bawaan `C:\Program Files\7-Zip\7z.exe` dicari otomatis. Lokasi lain bisa diisi lewat `MANGATL_7Z`.

Untuk DjVu, pasang DjVuLibre. Folder `DjVuLibre` di `C:\Program Files` atau `C:\Program Files (x86)` dicari otomatis. Lokasi lain bisa diisi lewat `MANGATL_DDJVU` (path lengkap `ddjvu.exe`, dengan `djvused.exe` di folder yang sama).

## Menyimpan API key

Buat file `.env` di folder tempat Anda menjalankan perintah. File ini tidak ikut ter-commit.

```
GEMINI_API_KEY=isi-key-anda
```

Environment variable yang sudah di-set di sistem selalu menang atas isi `.env`.

## Pemakaian

```bat
mangatl list
mangatl translate "C:\komik\contoh.cbr" --from en
mangatl translate "C:\komik\manga.cbz" --from ja --translator anthropic
```

Hasil bawaan disimpan di sebelah file masukan dengan akhiran `.id.cbz`, misalnya `contoh.id.cbz`. Opsi lain:

| Opsi | Arti |
|---|---|
| `--from en\|ja` | Bahasa sumber. Untuk `ja`, urutan baca kanan ke kiri. |
| `--translator NAMA` | `gemini` (bawaan), `anthropic`, `openai`, `groq`, `openrouter`, `deepseek`, `kiro` |
| `--ocr NAMA` | `auto` (bawaan): `manga-ocr` untuk Jepang bila terpasang, selain itu `gemini-vision` (butuh `GEMINI_API_KEY`) |
| `--sfx auto\|label\|skip` | Teks di luar balon (efek suara, papan nama). `auto`: diganti; di atas gambar, teks asli dihapus dengan inpainting LaMa. `label`: teks asli dibiarkan, terjemahan ditulis sebagai label bergaris tepi. `skip`: diabaikan. |
| `--sfx-detect` | Cari efek suara bergaya gambar (ドン, ガチャ, BOOM) dengan Gemini vision. Butuh `GEMINI_API_KEY`, menambah 1 panggilan API per halaman. Bawaan mati. |
| `--no-inpaint` | Matikan inpainting LaMa (model ~200 MB diunduh sekali). Teks bebas di atas gambar lalu diberi label. |
| `--font NAMA` | Font percakapan: `kalam` (bawaan, gaya lettering tangan), `comic-relief`, `comic-neue`, `patrick-hand` (sempit, muat lebih banyak) |
| `--sfx-font NAMA` | Font efek suara dan teks di luar balon. Bawaan `bangers` (kapital) |
| `--font-file FILE` | Font `.ttf`/`.otf` milik Anda untuk percakapan, misalnya font lettering komik berlisensi. Pastikan lisensinya mengizinkan pemakaian Anda |
| `--uppercase` | Tulis percakapan dengan huruf kapital, seperti komik Barat klasik |
| `--shorten` | Terjemahkan ulang hanya teks tersimpan yang terlalu panjang untuk balonnya. Memakai kuota API untuk baris-baris itu saja |
| `--format cbz\|folder` | Format hasil |
| `--output PATH` | Lokasi hasil |
| `--glossary FILE` | JSON `{"istilah asli": "terjemahan"}`, misalnya nama karakter |
| `--work-dir DIR` | Folder cache. Bawaan: `<hasil>.mangatl` |
| `-v` | Log lebih rinci |

Setiap baris dikirim ke LLM bersama perkiraan kapasitas balon (`max_chars`), dihitung dari ukuran balon, resolusi halaman, dan lebar huruf font. LLM diminta meringkas terjemahan yang lebih panjang dari itu, supaya teks tetap terbaca dan tidak mengecil.

Perintah aman dijalankan ulang. Hasil OCR dan terjemahan per halaman disimpan di folder cache, jadi halaman yang sudah selesai tidak memanggil API lagi.

### Penerjemah `kiro` (tanpa API terjemahan)

1. Jalankan `mangatl translate komik.cbz --translator kiro`. Untuk manga Jepang dengan manga-ocr terpasang, langkah ini tidak butuh API key sama sekali.
2. Perintah berhenti dengan kode keluar 3 dan menyebut lokasi `translations.json`.
3. Isi setiap nilai kosong di file itu, secara manual atau dengan bantuan Kiro.
4. Jalankan perintah yang sama lagi untuk menghasilkan CBZ.

## Konfigurasi penyedia

| Penyedia | Variabel kunci | Model bawaan |
|---|---|---|
| gemini | `GEMINI_API_KEY` | `gemini-helium` |
| anthropic | `ANTHROPIC_API_KEY` | `claude-sonnet-4-5` |
| openai | `OPENAI_API_KEY` | `gpt-4o-mini` |
| groq | `GROQ_API_KEY` | `llama-3.3-70b-versatile` |
| openrouter | `OPENROUTER_API_KEY` | `google/gemini-2.5-flash` |
| deepseek | `DEEPSEEK_API_KEY` | `deepseek-chat` |

Model dan alamat API bisa diganti dengan `MANGATL_<PENYEDIA>_MODEL` dan `MANGATL_<PENYEDIA>_BASE_URL`, misalnya `MANGATL_GEMINI_MODEL=gemini-2.5-pro`. Nama model bawaan bisa usang. Cek dokumentasi penyedia bila muncul error model tidak ditemukan.

Di free tier, penyedia bisa memakai data yang Anda kirim. Untuk pemakaian komersial, pakai tier berbayar.

## Pengembangan

```bat
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check . && mypy src tests
```

Tes bertanda `integration` mengunduh model detektor (sekitar 44 MB) dari Hugging Face sekali. Tes CBR/CB7 dan DjVu dilewati bila 7-Zip atau DjVuLibre tidak ditemukan. Tes file komik nyata berjalan bila `MANGATL_TESTDATA` menunjuk folder berisi `msm008.cbr`, `msm008.pdf`, `msm008.epub`, dan `msm008.djvu`.

## Lisensi pihak ketiga

- Detektor: [ogkalu/comic-text-and-bubble-detector](https://huggingface.co/ogkalu/comic-text-and-bubble-detector), Apache-2.0.
- OCR Jepang (opsional): [manga-ocr](https://github.com/kha-white/manga-ocr) dan model `kha-white/manga-ocr-base`, Apache-2.0.
- Inpainting: [ogkalu/lama-manga-onnx-dynamic](https://huggingface.co/ogkalu/lama-manga-onnx-dynamic) (Apache-2.0), dari AnimeMangaInpainting (MIT) dan big-lama (Apache-2.0).
- Font (semua SIL Open Font License 1.1, teks lisensi di `src/mangatl/render/fonts/OFL-*.txt`): Kalam Bold (Indian Type Foundry), Comic Relief Bold, Comic Neue Bold, Patrick Hand, Bangers.
- 7-Zip dan DjVuLibre (GPL) dipanggil sebagai program terpisah dan tidak didistribusikan bersama aplikasi ini.
