"""Tiny demo part (plate with fillets, a chamfer and two holes) as a third-angle DXF drawing.

Used for tests and as a template for what the labeler expects: DIMENSION entities for dimensions,
HIDDEN / CENTER linetypes for hidden and centre lines.
"""
from __future__ import annotations

from pathlib import Path

import ezdxf


def make_demo_plate_dxf(path: str | Path) -> Path:
    doc = ezdxf.new("R2010", setup=True)
    msp = doc.modelspace()
    vis = {"layer": "0"}
    hid = {"linetype": "HIDDEN"}
    cen = {"linetype": "CENTER"}

    # --- front view (0..100 x 0..60): chamfered top-left, filleted other corners, two holes
    for a, b in [((8, 0), (92, 0)), ((100, 8), (100, 52)), ((6, 60), (92, 60)), ((0, 8), (0, 54)), ((0, 54), (6, 60))]:
        msp.add_line(a, b, dxfattribs=vis)
    msp.add_arc((92, 52), 8, 0, 90, dxfattribs=vis)
    msp.add_arc((92, 8), 8, 270, 360, dxfattribs=vis)
    msp.add_arc((8, 8), 8, 180, 270, dxfattribs=vis)
    for cx in (25, 75):
        msp.add_circle((cx, 30), 6, dxfattribs=vis)
        msp.add_line((cx - 10, 30), (cx + 10, 30), dxfattribs=cen)
        msp.add_line((cx, 20), (cx, 40), dxfattribs=cen)

    # --- top view (above front): plan 100 x 20
    msp.add_lwpolyline([(0, 80), (100, 80), (100, 100), (0, 100)], close=True, dxfattribs=vis)
    for x in (6, 8, 92):
        msp.add_line((x, 80), (x, 100), dxfattribs=vis)
    for x in (19, 31, 69, 81):
        msp.add_line((x, 80), (x, 100), dxfattribs=hid)

    # --- right view (right of front): 20 x 60
    msp.add_lwpolyline([(120, 0), (140, 0), (140, 60), (120, 60)], close=True, dxfattribs=vis)
    for y in (8, 52, 54):
        msp.add_line((120, y), (140, y), dxfattribs=vis)
    for y in (24, 36):
        msp.add_line((120, y), (140, y), dxfattribs=hid)

    # --- dimensions
    style = "EZDXF"
    over = {"dimtxt": 3.5, "dimasz": 2.5, "dimlfac": 1.0, "dimdec": 1}
    msp.add_linear_dim(base=(0, -12), p1=(0, 0), p2=(100, 0), dimstyle=style, override=over).render()
    msp.add_linear_dim(base=(-12, 0), p1=(0, 0), p2=(0, 60), angle=90, dimstyle=style, override=over).render()
    msp.add_diameter_dim(center=(25, 30), radius=6, angle=45, dimstyle=style, override=over).render()
    msp.add_radius_dim(center=(92, 52), radius=8, angle=45, dimstyle=style, override=over).render()
    msp.add_linear_dim(base=(110, 0), p1=(100, 80), p2=(100, 100), angle=90, dimstyle=style, override=over).render()
    out = Path(path)
    doc.saveas(str(out))
    return out
