"""Halaman komik sintetis bebas hak cipta untuk tes."""

from dataclasses import dataclass

from PIL import Image, ImageDraw, ImageFont

PAGE_SIZE = (600, 900)


@dataclass(frozen=True)
class SyntheticBubble:
    box: tuple[int, int, int, int]
    text: str
    text_origin: tuple[int, int]


BUBBLES = (
    SyntheticBubble((40, 100, 260, 230), "I DON'T\nKNOW", (85, 140)),
    SyntheticBubble((300, 500, 560, 700), "WHAT IS\nTHAT?!", (345, 565)),
)


def bubble_page() -> Image.Image:
    """Halaman 600x900 dengan dua balon putih berteks di latar abu-abu."""
    image = Image.new("RGB", PAGE_SIZE, (170, 170, 170))
    draw = ImageDraw.Draw(image)
    draw.rectangle((20, 20, PAGE_SIZE[0] - 20, 300), fill=(120, 120, 120))
    font = ImageFont.load_default(size=26)
    for bubble in BUBBLES:
        draw.ellipse(bubble.box, fill="white", outline="black", width=4)
        draw.multiline_text(
            bubble.text_origin, bubble.text, fill="black", font=font, align="center"
        )
    return image
