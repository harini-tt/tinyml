"""Export the token diagram and legend from the finished poster as a vector PDF."""

from pathlib import Path

from pypdf import PdfReader, PdfWriter
from pypdf.generic import RectangleObject

root = Path(__file__).resolve().parents[1]
source = PdfReader(root / "poster.pdf")
if len(source.pages) != 1 or tuple(source.pages[0].mediabox) != (0, 0, 2592, 3456):
    raise ValueError("Expected the one-page, 36 × 48 inch poster")

writer = PdfWriter()
page = writer.add_page(source.pages[0])
# Coordinates in inches from the top-left edge of the poster.
left, top, right, bottom = 1.45, 5.65, 17.57, 11.00
crop = RectangleObject([left * 72, (48 - bottom) * 72, right * 72, (48 - top) * 72])
page.mediabox = crop
page.cropbox = crop
page.trimbox = crop
page.bleedbox = crop
page.artbox = crop
writer.add_metadata({"/Title": "From replica features to verified tokens"})
with (root / "figures" / "decoder-token-diagram.pdf").open("wb") as stream:
    writer.write(stream)
