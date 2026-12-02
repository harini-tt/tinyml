"""Export the method diagram from the finished poster as a vector PDF."""

from pathlib import Path

from pypdf import PageObject, PdfReader, PdfWriter, Transformation

root = Path(__file__).resolve().parents[1]
source = PdfReader(root / "poster.pdf")
if len(source.pages) != 1 or tuple(source.pages[0].mediabox) != (0, 0, 2592, 3456):
    raise ValueError("Expected the one-page, 36 × 48 inch poster")

# Coordinates in inches from the top-left edge of the poster.
left, top, right, bottom = 1.45, 5.65, 17.57, 11.00
# Move the diagram to the origin of a new page instead of cropping the poster page in place:
# macOS renders an in-place crop of a Tectonic (xdvipdfmx) build as a blank page.
page = PageObject.create_blank_page(width=(right - left) * 72, height=(bottom - top) * 72)
page.merge_transformed_page(source.pages[0], Transformation().translate(-left * 72, -(48 - bottom) * 72))

writer = PdfWriter()
writer.add_page(page)
writer.add_metadata({"/Title": "Two drafting stages, one BF16 pass"})
with (root / "figures" / "decoder-token-diagram.pdf").open("wb") as stream:
    writer.write(stream)
