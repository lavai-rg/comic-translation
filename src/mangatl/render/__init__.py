"""Tahap render: pengelompokan balon, tata letak teks, penghapusan, dan penggambaran."""

from mangatl.render.grouping import group_regions, reading_order
from mangatl.render.page import RenderResult, render_page

__all__ = ["RenderResult", "group_regions", "reading_order", "render_page"]
