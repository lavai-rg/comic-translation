"""Perkiraan kapasitas balon dalam jumlah karakter, untuk membatasi panjang terjemahan."""

from mangatl.models import BubbleText, TextKind
from mangatl.render.layout import LINE_SPACING, Measure

READABLE_RATIO = 0.011
MIN_READABLE_SIZE = 14
# Lebar baris efektif di balon lonjong (menyempit di atas/bawah) dan sisa bungkus kata.
LINE_FILL = 0.8
# Dikalibrasi pada 28 balon komik uji: perkiraan/kenyataan median 1,03. Faktor aman 0,9.
SAFETY = 0.9
FREE_WIDEN = 4
MIN_BUDGET = 6
_SAMPLE = "Aku tidak tahu harus berkata apa kepadamu, Sayang."


def readable_size(page_height: int) -> int:
    """Ukuran font (piksel) yang nyaman dibaca untuk halaman setinggi ``page_height``."""
    return max(MIN_READABLE_SIZE, round(READABLE_RATIO * page_height))


def char_budget(item: BubbleText, page_height: int, measure: Measure) -> int:
    """Jumlah karakter yang kira-kira muat di ``item`` pada ukuran font yang nyaman dibaca.

    Balon: jarak satu ukuran font dari garis tepi, lalu jumlah baris kali karakter per baris.
    Teks bebas yang sempit dan tinggi (teks vertikal) dianggap dilebarkan, sama seperti saat
    digambar. Ini perkiraan untuk LLM, bukan batas keras.
    """
    size = readable_size(page_height)
    char_width = measure(_SAMPLE, size) / len(_SAMPLE)
    line_height = size * LINE_SPACING
    if item.kind is TextKind.FREE:
        box = item.text
        width = float(min(max(box.width, box.height), FREE_WIDEN * box.width))
        height = float(box.height)
    else:
        width = float(item.bubble.width - 2 * size)
        height = float(item.bubble.height - 2 * size)
    if width <= 0 or height <= 0:
        return MIN_BUDGET
    lines = max(int(height / line_height), 1)
    per_line = width * LINE_FILL / char_width
    return max(MIN_BUDGET, int(SAFETY * lines * per_line))
