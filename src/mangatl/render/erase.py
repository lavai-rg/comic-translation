"""Menghapus teks asli: hanya piksel tinta di bagian dalam balon yang diganti warna kertas."""

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageDraw, ImageFilter

from mangatl.models import Box, BubbleText

Color = tuple[int, int, int]

INK_CONTRAST = 60
_MIN_PAD = 3
_PAD_RATIO = 0.06
_OUTLINE_INSET = 6
_DILATE_SIZE = 5
_PAPER_PERCENTILE = 90
_EXTREME_PERCENTILE = 2
_DARK_PAPER_PERCENTILE = 10
_LUMA = np.array([0.299, 0.587, 0.114])
_OUTLINE_GUARD = 9
_INK, _OUTSIDE, _INSIDE = 255, 128, 64
_RING_GAP = 3
_RING_WIDTH = 10
_PLAIN_MAX_INK = 0.02
_GAP_CLOSE = 3
_TEXTURE_SEED = 0
_EDGE_REACH = 9
_EDGE_CONTRAST = 25
_SEED_STEP = 6


def erase_text(image: Image.Image, item: BubbleText) -> Color:
    """Hapus tinta teks ``item`` pada ``image`` (diubah di tempat) dan kembalikan warna kertas.

    Kertas adalah warna dominan di area teks. Tinta adalah piksel yang kontrasnya minimal
    ``INK_CONTRAST`` terhadap kertas, sedikit dilebarkan untuk menutup anti-aliasing.
    Bagian luar balon (terjangkau dari tepi kotak balon tanpa melewati tinta) beserta garis
    tepinya dilindungi, sehingga balon elips dan gambar panel di sudut kotak tidak tersentuh.
    """
    area = erase_area(image, item)
    if area.width <= 0 or area.height <= 0:
        return (255, 255, 255)
    pixels = np.asarray(image.crop((area.x0, area.y0, area.x1, area.y1))).copy()
    ink, paper = _ink_mask(pixels)
    letters = dilate(ink, _DILATE_SIZE)
    protected = _protected(image, item, area, paper)
    erase = letters & ~protected
    pixels[erase] = _paper_texture(pixels, ~letters & ~protected, paper, int(erase.sum()))
    image.paste(Image.fromarray(pixels), (area.x0, area.y0))
    return paper


def _protected(
    image: Image.Image, item: BubbleText, area: Box, paper: Color
) -> npt.NDArray[np.bool_]:
    """Masker (seukuran ``area``) untuk luar balon dan garis tepinya.

    Bagian dalam ditandai dulu dari titik-titik kertas di tengah area teks, lalu bagian luar dari
    tepi kotak balon. Urutan ini membuat bagian luar tidak bisa bocor ke dalam meskipun
    kotak deteksi memotong balon. Celah kecil di garis tepi ditutup dengan melebarkan tinta.
    """
    if item.bubble == item.text:
        return np.zeros((area.height, area.width), dtype=bool)
    bubble = item.bubble
    crop = np.asarray(image.crop((bubble.x0, bubble.y0, bubble.x1, bubble.y1)))
    # Bingkai 1 piksel jadi penghalang saat mengisi bagian dalam, lalu dibuka untuk bagian luar.
    framed = np.full((bubble.height + 2, bubble.width + 2), _INK, dtype=np.uint8)
    framed[1:-1, 1:-1] = np.where(dilate(contrast_mask(crop, paper), _GAP_CLOSE), _INK, 0)
    # fromarray berbagi memori dengan array; floodfill butuh salinan yang bisa ditulis.
    mask = Image.fromarray(framed).copy()
    _fill_inside(mask, _clamp(item.text, bubble), bubble)
    labels = np.asarray(mask).copy()
    labels[[0, -1], :] = 0
    labels[:, [0, -1]] = 0
    mask = Image.fromarray(labels).copy()
    ImageDraw.floodfill(mask, (0, 0), _OUTSIDE)
    guarded = dilate(np.asarray(mask) == _OUTSIDE, 2 * _OUTLINE_GUARD + 1)[1:-1, 1:-1]
    top, left = area.y0 - bubble.y0, area.x0 - bubble.x0
    return guarded[top : top + area.height, left : left + area.width]


def _fill_inside(mask: Image.Image, text: Box, bubble: Box) -> None:
    """Tandai kertas yang terjangkau dari grid titik di separuh tengah ``text`` sebagai dalam.

    Hanya bagian tengah yang dipakai karena sudut kotak teks bisa berada di luar balon elips.
    """
    inset_x, inset_y = text.width // 4, text.height // 4
    for y in range(text.y0 + inset_y, text.y1 - inset_y, _SEED_STEP):
        for x in range(text.x0 + inset_x, text.x1 - inset_x, _SEED_STEP):
            point = (x - bubble.x0 + 1, y - bubble.y0 + 1)
            if mask.getpixel(point) == 0:
                ImageDraw.floodfill(mask, point, _INSIDE)


def is_plain_background(image: Image.Image, box: Box) -> bool:
    """True jika cincin di sekitar ``box`` hampir tanpa tinta (kertas polos, bukan gambar).

    Isi kotak tidak bisa dipakai karena huruf dan garis gambar sama-sama tinta. Cincin
    selebar ``_RING_WIDTH`` dimulai ``_RING_GAP`` piksel di luar kotak agar sisa huruf
    yang sedikit keluar kotak tidak ikut terhitung.
    """
    whole = Box(0, 0, image.width, image.height)
    outer = _clamp(_grow(box, _RING_GAP + _RING_WIDTH), whole)
    inner = _clamp(_grow(box, _RING_GAP), whole)
    pixels = np.asarray(image.convert("RGB").crop((outer.x0, outer.y0, outer.x1, outer.y1)))
    ring = np.ones(pixels.shape[:2], dtype=bool)
    ring[inner.y0 - outer.y0 : inner.y1 - outer.y0, inner.x0 - outer.x0 : inner.x1 - outer.x0] = (
        False
    )
    if not ring.any():
        return False
    luma = pixels[ring].astype(np.float64) @ _LUMA
    paper = float(np.percentile(luma, _PAPER_PERCENTILE))
    return bool((np.abs(luma - paper) >= INK_CONTRAST).mean() <= _PLAIN_MAX_INK)


def erase_area(image: Image.Image, item: BubbleText) -> Box:
    """Area teks yang sedikit dilebarkan, dijepit ke bagian dalam balon (garis tepi aman)."""
    whole = Box(0, 0, image.width, image.height)
    limit = (
        whole if item.bubble == item.text else _clamp(_grow(item.bubble, -_OUTLINE_INSET), whole)
    )
    pad = max(_MIN_PAD, round(_PAD_RATIO * min(item.text.width, item.text.height)))
    return _clamp(_grow(item.text, pad), limit)


def _ink_mask(pixels: npt.NDArray[np.uint8]) -> tuple[npt.NDArray[np.bool_], Color]:
    luma = pixels.astype(np.float64) @ _LUMA
    darkest, low, middle, high, brightest = np.percentile(
        luma, [_EXTREME_PERCENTILE, _DARK_PAPER_PERCENTILE, 50, _PAPER_PERCENTILE,
               100 - _EXTREME_PERCENTILE]
    )  # fmt: skip
    # Tinta ada di ekor yang lebih jauh dari median (kertas, termasuk halftone, adalah mayoritas).
    dark_paper = bool(middle - darkest < brightest - middle)
    # Ambang di tengah antara tinta terpekat dan kertas, minimal INK_CONTRAST dari kertas.
    # Huruf dicetak pekat, sedangkan titik raster (halftone) kertas tua bernada menengah,
    # jadi titik raster tidak ikut dihapus dan tidak meninggalkan kotak berwarna rata.
    # Tepi huruf yang lebih terang ikut dihapus bila menempel inti huruf (ambang dua tahap).
    if dark_paper:
        core = luma > max(low + INK_CONTRAST, (low + brightest) / 2)
        loose = luma > low + _EDGE_CONTRAST
    else:
        core = luma < min(high - INK_CONTRAST, (darkest + high) / 2)
        loose = luma < high - _EDGE_CONTRAST
    ink = loose & dilate(core, _EDGE_REACH)
    background = pixels[~ink]
    if background.size == 0:
        return ink, (0, 0, 0) if dark_paper else (255, 255, 255)
    red, green, blue = (int(v) for v in np.median(background, axis=0))
    return ink, (red, green, blue)


def _paper_texture(
    pixels: npt.NDArray[np.uint8], source: npt.NDArray[np.bool_], paper: Color, count: int
) -> npt.NDArray[np.uint8]:
    """``count`` piksel acak dari kertas di ``source`` agar bekas huruf ikut bertekstur.

    Hanya piksel yang nadanya dekat warna kertas yang diambil, jadi gambar yang ikut masuk
    area tidak tersebar ke bekas huruf. Seed tetap supaya hasil render bisa diulang.
    """
    candidates = pixels[source]
    if candidates.size:
        paper_luma = float(np.array(paper, dtype=np.float64) @ _LUMA)
        close = np.abs(candidates.astype(np.float64) @ _LUMA - paper_luma) < INK_CONTRAST / 2
        candidates = candidates[close]
    if not candidates.size:
        return np.tile(np.array(paper, dtype=np.uint8), (count, 1))
    rng = np.random.default_rng(_TEXTURE_SEED)
    return candidates[rng.integers(len(candidates), size=count)]


def contrast_mask(pixels: npt.NDArray[np.uint8], paper: Color) -> npt.NDArray[np.bool_]:
    """Piksel (garis tepi, tinta) yang kecerahannya berbeda dari kertas minimal ``INK_CONTRAST``."""
    luma = pixels.astype(np.float64) @ _LUMA
    paper_luma = float(np.array(paper, dtype=np.float64) @ _LUMA)
    return np.asarray(np.abs(luma - paper_luma) >= INK_CONTRAST)


def dilate(mask: npt.NDArray[np.bool_], size: int) -> npt.NDArray[np.bool_]:
    """Perlebar area True dengan jendela persegi ``size`` x ``size``."""
    grown = Image.fromarray(mask.astype(np.uint8) * 255).filter(ImageFilter.MaxFilter(size))
    return np.asarray(grown) > 0


def _grow(box: Box, amount: int) -> Box:
    return Box(box.x0 - amount, box.y0 - amount, box.x1 + amount, box.y1 + amount)


def _clamp(box: Box, limit: Box) -> Box:
    return Box(
        max(box.x0, limit.x0), max(box.y0, limit.y0),
        min(box.x1, limit.x1), min(box.y1, limit.y1),
    )  # fmt: skip
