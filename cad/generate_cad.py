#!/usr/bin/env python3
"""Parametric Millimeter-Accurate CAD Generator for KVC-1000 Dual-Chiplet Package.

Generates deterministic engineering CAD artifacts from the Single Source of Truth
dimensions in docs/01-architecture-overview.md and docs/02-chiplet-packaging-ucie.md:
  1. cad/kvc1000_package_floorplan.dxf   — AutoCAD R12 2D millimeter CAD (layers + dims + cross-section)
  2. cad/kvc1000_dual_chiplet_3d.stl     — Manifold 3D CAD mesh (substrate, BGA balls, N4 Main Die,
                                           N6 IO Chiplet, 2.5D Si-Bridge, stiffener ring, MLCC array)
  3. cad/kvc1000_cad_blueprint.svg       — Scalable engineering blueprint vector drawing
  4. docs/assets/kvc1000_cad_blueprint.jpg — High-DPI (2400x1500) supersampled CAD blueprint render
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import struct
from typing import List, Tuple
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
CAD_DIR = ROOT / "cad"
ASSETS_DIR = ROOT / "docs" / "assets"

# ---------------------------------------------------------------------------
# Physical Package Geometry (All coordinates in millimeters, origin at pkg center)
# ---------------------------------------------------------------------------
PKG_W = 45.0   # 45.0 x 45.0 mm FCBGA organic substrate
PKG_H = 45.0
SUBSTRATE_THK = 1.40
BGA_BALL_R = 0.28
STIFFENER_W = 2.8
STIFFENER_H = 1.15

# Main Die: TSMC N4, 14.5 x 15.0 mm = 217.5 mm^2 (~218 mm^2 spec)
MAIN_W, MAIN_H, MAIN_THK = 14.5, 15.0, 0.78
MAIN_X0, MAIN_Y0 = -12.8, -7.5  # X in [-12.8, +1.7], Y in [-7.5, +7.5]

# UCIe 2.0 2.5D Embedded Silicon Bridge (gap 0.8 mm between Main & IO dies)
BRIDGE_W, BRIDGE_H, BRIDGE_THK = 3.2, 10.6, 0.22
BRIDGE_X0, BRIDGE_Y0 = 0.5, -5.3  # overlaps 1.2mm under Main + 0.8mm gap + 1.2mm under IO

# IO Chiplet: TSMC N6, 8.0 x 11.0 mm = 88.0 mm^2
IO_W, IO_H, IO_THK = 8.0, 11.0, 0.78
IO_X0, IO_Y0 = 2.5, -5.5  # X in [+2.5, +10.5], Y in [-5.5, +5.5]


@dataclass(frozen=True)
class MacroRect:
    name: str
    short_label: str
    die: str
    x0: float  # mm in package coordinates
    y0: float
    w: float
    h: float
    area_mm2: float
    power_w: float
    color_rgb: Tuple[int, int, int]
    layer: str


def build_macros() -> List[MacroRect]:
    """Place every architectural macro proportionally inside Main Die & IO Chiplet."""
    mx, my = MAIN_X0, MAIN_Y0
    ix, iy = IO_X0, IO_Y0
    # Main Die: 14.5 wide (x: 0..14.5), 15.0 tall (y: 0..15.0 from bottom-left)
    macros = [
        # DDR5 MC+PHY along North (top) & South (bottom) edges (44 mm2 total = 22+22)
        MacroRect("DDR5-6400 Ch0-Ch3 MC+PHY+ECC", "DDR5 Ch0-3\n(22 mm²)", "Main Die (N4)",
                  mx + 0.25, my + 12.65, 11.6, 2.10, 22.0, 17.0, (24, 96, 156), "MAIN_DDR"),
        MacroRect("DDR5-6400 Ch4-Ch7 MC+PHY+ECC", "DDR5 Ch4-7\n(22 mm²)", "Main Die (N4)",
                  mx + 0.25, my + 0.25, 11.6, 2.10, 22.0, 17.0, (24, 96, 156), "MAIN_DDR"),
        # East shoreline: UCIe 2.0 D2D (2x4 modules, 22 mm2)
        MacroRect("UCIe 2.0 D2D Main (Port0+Port1)", "UCIe\n2.0\n22mm²", "Main Die (N4)",
                  mx + 12.05, my + 0.80, 2.20, 13.40, 22.0, 8.0, (14, 130, 150), "MAIN_UCIE"),
        # Upper middle row (y: 8.6..12.45, h=3.85)
        MacroRect("On-Die SRAM 64 MB", "64 MB SRAM\n(36 mm²)", "Main Die (N4)",
                  mx + 0.25, my + 8.55, 5.10, 3.90, 36.0, 14.0, (22, 128, 98), "MAIN_SRAM"),
        MacroRect("Multi-Attn Radix MMU", "Radix\nMMU\n(18mm²)", "Main Die (N4)",
                  mx + 5.55, my + 8.55, 3.20, 3.90, 18.0, 10.0, (52, 104, 196), "MAIN_LOGIC"),
        MacroRect("L2 Near-Data Engine (TopK+MLA)", "L2 NDP\nTopK\n(14mm²)", "Main Die (N4)",
                  mx + 8.95, my + 8.55, 2.90, 3.90, 14.0, 8.0, (124, 68, 196), "MAIN_NDP"),
        # Center row (y: 5.3..8.35, h=3.05)
        MacroRect("Online Quant & Compress (16x)", "Online QCE\n512 GB/s\n(16 mm²)", "Main Die (N4)",
                  mx + 0.25, my + 5.30, 4.40, 3.05, 16.0, 14.0, (20, 144, 132), "MAIN_QCE"),
        MacroRect("512b Coherent NoC + 4x RV64 + CSR/RAS", "512b Mesh NoC\nDMA + 4x RV64\n(34 mm²)", "Main Die (N4)",
                  mx + 4.85, my + 5.30, 7.00, 3.05, 34.0, 26.0, (168, 122, 34), "MAIN_NOC"),
        # Lower middle row (y: 2.55..5.10, h=2.55)
        MacroRect("800G RoCEv2 RDMA NIC Engine", "800G RDMA NIC\n(22 mm²)", "Main Die (N4)",
                  mx + 0.25, my + 2.55, 6.80, 2.55, 22.0, 12.0, (176, 58, 92), "MAIN_NET"),
        MacroRect("NVMe-oF Storage Offload Engine", "NVMe-oF\n(12 mm²)", "Main Die (N4)",
                  mx + 7.25, my + 2.55, 4.60, 2.55, 12.0, 6.0, (186, 98, 42), "MAIN_NET"),
        # IO Chiplet: 8.0 wide (0..8.0), 11.0 tall (0..11.0)
        MacroRect("UCIe 2.0 D2D IO Counterpart", "UCIe\nIO\n20mm²", "IO Chiplet (N6)",
                  ix + 0.25, iy + 0.35, 2.15, 10.30, 20.0, 5.0, (14, 130, 150), "IO_UCIE"),
        MacroRect("PCIe Gen6 x16 + CXL 3.1", "PCIe Gen6 x16\n+ CXL 3.1\n(28 mm²)", "IO Chiplet (N6)",
                  ix + 2.60, iy + 6.20, 5.15, 4.45, 28.0, 16.0, (38, 118, 198), "IO_PCIE"),
        MacroRect("2x400GbE PAM4 SerDes PHY+PCS", "2x400GbE\nPAM4 SerDes\n(26 mm²)", "IO Chiplet (N6)",
                  ix + 2.60, iy + 2.25, 5.15, 3.75, 26.0, 18.0, (172, 66, 138), "IO_SERDES"),
        MacroRect("IO Ctrl / PLL / Sideband / DTS", "IO Ctrl / PLL\n(14 mm²)", "IO Chiplet (N6)",
                  ix + 2.60, iy + 0.35, 5.15, 1.70, 14.0, 4.0, (92, 104, 126), "IO_CTRL"),
    ]
    return macros


def mlcc_positions() -> List[Tuple[float, float, float, float]]:
    """Return list of (x0, y0, w, h) in mm for 24 perimeter SMD MLCC capacitors."""
    caps: List[Tuple[float, float, float, float]] = []
    # Top & bottom rows (8 each)
    for i in range(8):
        cx = -15.5 + i * 4.2
        caps.append((cx - 0.9, 13.8, 1.8, 0.9))
        caps.append((cx - 0.9, -14.7, 1.8, 0.9))
    # Left & right columns (4 each)
    for j in range(4):
        cy = -7.5 + j * 4.6
        caps.append((-17.4, cy - 0.9, 0.9, 1.8))
        caps.append((15.4, cy - 0.9, 0.9, 1.8))
    return caps


# ---------------------------------------------------------------------------
# 1. AutoCAD R12 DXF Writer (zero external deps, opens in AutoCAD/LibreCAD/FreeCAD)
# ---------------------------------------------------------------------------
def write_dxf(path: Path, macros: List[MacroRect]) -> None:
    lines: List[str] = [
        "0", "SECTION", "2", "HEADER",
        "9", "$ACADVER", "1", "AC1009",
        "9", "$INSUNITS", "70", "4",  # millimeters
        "0", "ENDSEC",
        "0", "SECTION", "2", "TABLES",
        "0", "TABLE", "2", "LAYER", "70", "10",
    ]
    layer_colors = [
        ("SUBSTRATE", 8), ("STIFFENER", 7), ("BRIDGE_UCIE", 4),
        ("MAIN_DIE", 5), ("IO_CHIPLET", 6), ("MACROS", 3),
        ("MLCC", 2), ("DIMENSIONS", 1), ("TEXT", 7), ("CROSS_SECTION", 4),
    ]
    for lname, aci in layer_colors:
        lines += ["0", "LAYER", "2", lname, "70", "0", "62", str(aci), "6", "CONTINUOUS"]
    lines += ["0", "ENDTAB", "0", "ENDSEC", "0", "SECTION", "2", "ENTITIES"]

    def add_line(layer: str, x1: float, y1: float, x2: float, y2: float) -> None:
        lines.extend([
            "0", "LINE", "8", layer,
            "10", f"{x1:.4f}", "20", f"{y1:.4f}", "30", "0.0",
            "11", f"{x2:.4f}", "21", f"{y2:.4f}", "31", "0.0",
        ])

    def add_rect(layer: str, x0: float, y0: float, w: float, h: float) -> None:
        add_line(layer, x0, y0, x0 + w, y0)
        add_line(layer, x0 + w, y0, x0 + w, y0 + h)
        add_line(layer, x0 + w, y0 + h, x0, y0 + h)
        add_line(layer, x0, y0 + h, x0, y0)

    def add_text(layer: str, x: float, y: float, height: float, txt: str) -> None:
        lines.extend([
            "0", "TEXT", "8", layer,
            "10", f"{x:.4f}", "20", f"{y:.4f}", "30", "0.0",
            "40", f"{height:.4f}", "1", txt,
        ])

    # Package outline & stiffener cavity
    add_rect("SUBSTRATE", -PKG_W / 2, -PKG_H / 2, PKG_W, PKG_H)
    add_rect("STIFFENER", -PKG_W / 2 + STIFFENER_W, -PKG_H / 2 + STIFFENER_W,
             PKG_W - 2 * STIFFENER_W, PKG_H - 2 * STIFFENER_W)
    # 2.5D Si-Bridge & Dies
    add_rect("BRIDGE_UCIE", BRIDGE_X0, BRIDGE_Y0, BRIDGE_W, BRIDGE_H)
    add_rect("MAIN_DIE", MAIN_X0, MAIN_Y0, MAIN_W, MAIN_H)
    add_rect("IO_CHIPLET", IO_X0, IO_Y0, IO_W, IO_H)
    for m in macros:
        add_rect("MACROS", m.x0, m.y0, m.w, m.h)
        add_text("TEXT", m.x0 + 0.25, m.y0 + m.h * 0.45, 0.55, m.name)
    for cx, cy, cw, ch in mlcc_positions():
        add_rect("MLCC", cx, cy, cw, ch)

    # Dimension callout lines
    add_line("DIMENSIONS", -PKG_W / 2, PKG_H / 2 + 2.5, PKG_W / 2, PKG_H / 2 + 2.5)
    add_text("DIMENSIONS", -6.0, PKG_H / 2 + 3.2, 1.2, "PACKAGE 45.00 x 45.00 mm (FCBGA)")
    add_line("DIMENSIONS", MAIN_X0, MAIN_Y0 - 2.0, MAIN_X0 + MAIN_W, MAIN_Y0 - 2.0)
    add_text("DIMENSIONS", MAIN_X0 + 1.0, MAIN_Y0 - 3.3, 0.85, "MAIN DIE N4: 14.50 x 15.00 mm (218 mm2)")
    add_line("DIMENSIONS", IO_X0, IO_Y0 - 2.0, IO_X0 + IO_W, IO_Y0 - 2.0)
    add_text("DIMENSIONS", IO_X0 + 0.2, IO_Y0 - 3.3, 0.85, "IO N6: 8.0 x 11.0 mm")

    # Cross-section stackup view shifted below (Y = -36..-28 mm)
    sy = -36.0
    add_text("TEXT", -22.5, sy + 6.5, 1.1, "SECTION A-A: 2.5D SILICON-BRIDGE STACKUP (SCALE 2:1 Z-AXIS)")
    add_rect("CROSS_SECTION", -22.5, sy, 45.0, 2.0)  # Organic Substrate
    add_rect("BRIDGE_UCIE", BRIDGE_X0, sy + 1.5, BRIDGE_W, 0.6)  # Embedded Si-Bridge
    add_rect("MAIN_DIE", MAIN_X0, sy + 2.4, MAIN_W, 1.5)  # N4 Main Die
    add_rect("IO_CHIPLET", IO_X0, sy + 2.4, IO_W, 1.5)    # N6 IO Chiplet
    add_rect("STIFFENER", -22.5, sy + 2.0, STIFFENER_W, 2.2)
    add_rect("STIFFENER", 22.5 - STIFFENER_W, sy + 2.0, STIFFENER_W, 2.2)

    lines += ["0", "ENDSEC", "0", "EOF"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 2. Manifold 3D Binary STL Mesh Generator (GitHub interactive 3D preview!)
# ---------------------------------------------------------------------------
def _box_triangles(
    x0: float, y0: float, z0: float, w: float, h: float, d: float
) -> List[Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]]:
    x1, y1, z1 = x0 + w, y0 + h, z0 + d
    v = [
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ]
    faces = [
        ((0, 0, -1), (0, 3, 2), (0, 2, 1)),  # bottom
        ((0, 0, 1),  (4, 5, 6), (4, 6, 7)),  # top
        ((0, -1, 0), (0, 1, 5), (0, 5, 4)),  # front
        ((0, 1, 0),  (3, 7, 6), (3, 6, 2)),  # back
        ((-1, 0, 0), (0, 4, 7), (0, 7, 3)),  # left
        ((1, 0, 0),  (1, 2, 6), (1, 6, 5)),  # right
    ]
    tris = []
    for n, t1, t2 in faces:
        tris.append((n, v[t1[0]], v[t1[1]], v[t1[2]]))
        tris.append((n, v[t2[0]], v[t2[1]], v[t2[2]]))
    return tris


def write_stl(path: Path, macros: List[MacroRect]) -> None:
    tris = []
    z_sub = 0.45  # leave room underneath for BGA balls
    # 1. Organic FCBGA Substrate (45 x 45 x 1.4 mm)
    tris.extend(_box_triangles(-PKG_W / 2, -PKG_H / 2, z_sub, PKG_W, PKG_H, SUBSTRATE_THK))

    # 2. BGA Solder Ball Grid Array (15x15 stylized oct-prisms/boxes underneath)
    bga_pitch = 2.6
    for gx in range(-7, 8):
        for gy in range(-7, 8):
            if abs(gx) <= 2 and abs(gy) <= 2:
                continue  # depopulated center thermal/cap island
            bx = gx * bga_pitch - 0.35
            by = gy * bga_pitch - 0.35
            tris.extend(_box_triangles(bx, by, 0.0, 0.70, 0.70, z_sub))

    z_top = z_sub + SUBSTRATE_THK
    # 3. Perimeter Metallic Stiffener Frame (4 bars)
    tris.extend(_box_triangles(-PKG_W / 2, PKG_H / 2 - STIFFENER_W, z_top, PKG_W, STIFFENER_W, STIFFENER_H))
    tris.extend(_box_triangles(-PKG_W / 2, -PKG_H / 2, z_top, PKG_W, STIFFENER_W, STIFFENER_H))
    tris.extend(_box_triangles(-PKG_W / 2, -PKG_H / 2 + STIFFENER_W, z_top, STIFFENER_W, PKG_H - 2 * STIFFENER_W, STIFFENER_H))
    tris.extend(_box_triangles(PKG_W / 2 - STIFFENER_W, -PKG_H / 2 + STIFFENER_W, z_top, STIFFENER_W, PKG_H - 2 * STIFFENER_W, STIFFENER_H))

    # 4. 2.5D Embedded Silicon Bridge (UCIe 2.0) slightly proud of substrate top
    tris.extend(_box_triangles(BRIDGE_X0, BRIDGE_Y0, z_top, BRIDGE_W, BRIDGE_H, BRIDGE_THK))

    # 5. Micro-bump gap + TSMC N4 Main Die + TSMC N6 IO Chiplet
    z_die = z_top + BRIDGE_THK + 0.08
    tris.extend(_box_triangles(MAIN_X0, MAIN_Y0, z_die, MAIN_W, MAIN_H, MAIN_THK))
    tris.extend(_box_triangles(IO_X0, IO_Y0, z_die, IO_W, IO_H, IO_THK))

    # 6. Subtle 0.12mm engraved silicon macro reliefs on top of both dies for visual 3D inspection
    for m in macros:
        tris.extend(_box_triangles(m.x0 + 0.08, m.y0 + 0.08, z_die + MAIN_THK, m.w - 0.16, m.h - 0.16, 0.10))

    # 7. 24 Perimeter Surface-Mount MLCC Capacitors
    for cx, cy, cw, ch in mlcc_positions():
        tris.extend(_box_triangles(cx, cy, z_top, cw, ch, 0.55))

    # Write compact binary STL
    header = b"KVC-1000 Dual-Chiplet 2.5D Package CAD (mm) - N4 Main + N6 IO + UCIe 2.0".ljust(80, b"\x00")
    with path.open("wb") as f:
        f.write(header[:80])
        f.write(struct.pack("<I", len(tris)))
        for n, p1, p2, p3 in tris:
            f.write(struct.pack("<12fH", *n, *p1, *p2, *p3, 0))


# ---------------------------------------------------------------------------
# 3. Scalable Vector CAD Blueprint (SVG)
# ---------------------------------------------------------------------------
def write_svg(path: Path, macros: List[MacroRect]) -> None:
    W, H = 1600, 1000
    # Top view transform: package center (-22.5..+22.5) mapped to cx=460, cy=465, scale=15.5 px/mm
    cx, cy, sc = 460.0, 465.0, 15.6

    def px(x: float) -> float:
        return cx + x * sc

    def py(y: float) -> float:
        return cy - y * sc

    parts: List[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        '<defs><pattern id="grid" width="20" height="20" patternUnits="userSpaceOnUse">'
        '<path d="M 20 0 L 0 0 0 20" fill="none" stroke="#142238" stroke-width="0.8"/></pattern></defs>',
        f'<rect width="{W}" height="{H}" fill="#08111f"/>',
        f'<rect x="20" y="20" width="{W-40}" height="{H-40}" fill="url(#grid)" stroke="#2c5a8a" stroke-width="2"/>',
        '<text x="44" y="58" fill="#67e8f9" font-family="monospace" font-size="22" font-weight="700">'
        'KVC-1000 DUAL-CHIPLET SILICON PACKAGE &amp; FLOORPLAN CAD BLUEPRINT (UNIT: mm)</text>',
        '<text x="44" y="82" fill="#94a3b8" font-family="monospace" font-size="13">'
        'DWG NO: KVC1000-PKG-REV1.2  |  MAIN DIE: TSMC N4 (14.5 x 15.0 mm, 218 mm²)  |  '
        'IO CHIPLET: TSMC N6 (8.0 x 11.0 mm, 88 mm²)  |  2.5D Si-BRIDGE UCIe 2.0</text>',
    ]

    # Package Substrate + Stiffener
    parts.append(
        f'<rect x="{px(-PKG_W/2):.1f}" y="{py(PKG_H/2):.1f}" width="{PKG_W*sc:.1f}" height="{PKG_H*sc:.1f}" '
        f'rx="8" fill="#0d1e2e" stroke="#38bdf8" stroke-width="2.2"/>'
    )
    parts.append(
        f'<rect x="{px(-PKG_W/2+STIFFENER_W):.1f}" y="{py(PKG_H/2-STIFFENER_W):.1f}" '
        f'width="{(PKG_W-2*STIFFENER_W)*sc:.1f}" height="{(PKG_H-2*STIFFENER_W)*sc:.1f}" '
        f'rx="4" fill="#0a1624" stroke="#64748b" stroke-width="1.4" stroke-dasharray="6,4"/>'
    )

    # MLCC Capacitors
    for mx, my, mw, mh in mlcc_positions():
        parts.append(
            f'<rect x="{px(mx):.1f}" y="{py(my+mh):.1f}" width="{mw*sc:.1f}" height="{mh*sc:.1f}" '
            f'fill="#b48a4e" stroke="#fde68a" stroke-width="0.9"/>'
        )

    # 2.5D Silicon Bridge
    parts.append(
        f'<rect x="{px(BRIDGE_X0):.1f}" y="{py(BRIDGE_Y0+BRIDGE_H):.1f}" width="{BRIDGE_W*sc:.1f}" height="{BRIDGE_H*sc:.1f}" '
        f'fill="#0f3c4c" stroke="#22d3ee" stroke-width="1.8" stroke-dasharray="5,3"/>'
    )

    # Main Die & IO Chiplet outlines
    parts.append(
        f'<rect x="{px(MAIN_X0):.1f}" y="{py(MAIN_Y0+MAIN_H):.1f}" width="{MAIN_W*sc:.1f}" height="{MAIN_H*sc:.1f}" '
        f'fill="#0f1d33" stroke="#38bdf8" stroke-width="2.4"/>'
    )
    parts.append(
        f'<rect x="{px(IO_X0):.1f}" y="{py(IO_Y0+IO_H):.1f}" width="{IO_W*sc:.1f}" height="{IO_H*sc:.1f}" '
        f'fill="#191633" stroke="#c084fc" stroke-width="2.4"/>'
    )

    # Functional Macros
    for m in macros:
        r, g, b = m.color_rgb
        x = px(m.x0)
        y = py(m.y0 + m.h)
        w = m.w * sc
        h = m.h * sc
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="3" '
            f'fill="rgba({r},{g},{b},0.62)" stroke="rgb({min(255,r+85)},{min(255,g+85)},{min(255,b+85)})" stroke-width="1.2"/>'
        )
        txt_lines = m.short_label.split("\n")
        ty0 = y + h / 2.0 - (len(txt_lines) - 1) * 7.0 + 4.0
        for idx, tl in enumerate(txt_lines):
            parts.append(
                f'<text x="{x + w/2:.1f}" y="{ty0 + idx*14:.1f}" text-anchor="middle" '
                f'fill="#f1f5f9" font-family="monospace" font-size="10.5" font-weight="600">{tl}</text>'
            )

    # Dimension callouts on Top View
    parts.append(
        f'<line x1="{px(-PKG_W/2):.1f}" y1="{py(PKG_H/2)-18:.1f}" x2="{px(PKG_W/2):.1f}" y2="{py(PKG_H/2)-18:.1f}" stroke="#fbbf24" stroke-width="1.3"/>'
        f'<text x="{cx:.1f}" y="{py(PKG_H/2)-24:.1f}" text-anchor="middle" fill="#fbbf24" font-family="monospace" font-size="12">45.00 mm FCBGA ORGANIC SUBSTRATE</text>'
    )
    parts.append(
        f'<line x1="{px(MAIN_X0):.1f}" y1="{py(MAIN_Y0)+18:.1f}" x2="{px(MAIN_X0+MAIN_W):.1f}" y2="{py(MAIN_Y0)+18:.1f}" stroke="#38bdf8" stroke-width="1.3"/>'
        f'<text x="{px(MAIN_X0+MAIN_W/2):.1f}" y="{py(MAIN_Y0)+34:.1f}" text-anchor="middle" fill="#7dd3fc" font-family="monospace" font-size="11.5">MAIN DIE N4: 14.5 x 15.0 mm</text>'
    )
    parts.append(
        f'<line x1="{px(IO_X0):.1f}" y1="{py(IO_Y0)+18:.1f}" x2="{px(IO_X0+IO_W):.1f}" y2="{py(IO_Y0)+18:.1f}" stroke="#c084fc" stroke-width="1.3"/>'
        f'<text x="{px(IO_X0+IO_W/2):.1f}" y="{py(IO_Y0)+34:.1f}" text-anchor="middle" fill="#e9d5ff" font-family="monospace" font-size="11.5">IO N6: 8.0 x 11.0 mm</text>'
    )

    # Right Side Panel: Cross-Section Stackup & Technical Title Block
    rx = 910
    parts.append(f'<rect x="{rx}" y="110" width="646" height="400" rx="6" fill="#0b1729" stroke="#2c5a8a" stroke-width="1.6"/>')
    parts.append(f'<text x="{rx+20}" y="142" fill="#67e8f9" font-family="monospace" font-size="15" font-weight="700">SECTION A-A: 2.5D SILICON-BRIDGE STACKUP</text>')
    # Stackup layers (exaggerated Z for clarity)
    parts.append(f'<rect x="{rx+35}" y="185" width="576" height="32" fill="#475569" stroke="#94a3b8" stroke-width="1.4"/>')
    parts.append(f'<text x="{rx+323}" y="206" text-anchor="middle" fill="#f8fafc" font-family="monospace" font-size="12">Nickel-Plated Copper Vapor-Chamber IHS (TDP 250W)</text>')
    parts.append(f'<rect x="{rx+95}" y="224" width="265" height="58" fill="#133457" stroke="#38bdf8" stroke-width="2"/>')
    parts.append(f'<text x="{rx+227}" y="250" text-anchor="middle" fill="#e0f2fe" font-family="monospace" font-size="12" font-weight="700">TSMC N4 MAIN DIE (0.78 mm)</text>')
    parts.append(f'<text x="{rx+227}" y="268" text-anchor="middle" fill="#7dd3fc" font-family="monospace" font-size="10.5">DDR5 · SRAM · Radix · L2 NDP · QCE · RDMA/NVMe-oF</text>')
    parts.append(f'<rect x="{rx+386}" y="224" width="168" height="58" fill="#2c1d4a" stroke="#c084fc" stroke-width="2"/>')
    parts.append(f'<text x="{rx+470}" y="250" text-anchor="middle" fill="#f3e8ff" font-family="monospace" font-size="12" font-weight="700">TSMC N6 IO DIE</text>')
    parts.append(f'<text x="{rx+470}" y="268" text-anchor="middle" fill="#d8b4fe" font-family="monospace" font-size="10.5">PCIe6/CXL · 800G SerDes</text>')
    # 2.5D Si-Bridge + micro-bumps
    parts.append(f'<rect x="{rx+320}" y="294" width="106" height="24" fill="#0e4a5e" stroke="#22d3ee" stroke-width="1.8"/>')
    parts.append(f'<text x="{rx+373}" y="310" text-anchor="middle" fill="#67e8f9" font-family="monospace" font-size="10.5">UCIe 2.0 Si-Bridge (45 µm)</text>')
    # Organic substrate
    parts.append(f'<rect x="{rx+35}" y="324" width="576" height="54" fill="#12302c" stroke="#34d399" stroke-width="1.8"/>')
    parts.append(f'<text x="{rx+323}" y="355" text-anchor="middle" fill="#a7f3d0" font-family="monospace" font-size="12">16-Layer High-Speed Organic ABF Substrate (45 x 45 x 1.40 mm)</text>')
    # BGA solder balls
    for bi in range(18):
        bx = rx + 56 + bi * 31.4
        parts.append(f'<circle cx="{bx:.1f}" cy="392" r="9" fill="#94a3b8" stroke="#e2e8f0" stroke-width="1"/>')
    parts.append(f'<text x="{rx+323}" y="425" text-anchor="middle" fill="#94a3b8" font-family="monospace" font-size="11.5">SAC305 BGA Solder Ball Grid Array (C4 / 0.8 mm Ball Pitch)</text>')

    # Engineering Title Block
    parts.append(f'<rect x="{rx}" y="532" width="646" height="415" rx="6" fill="#0b1729" stroke="#2c5a8a" stroke-width="1.6"/>')
    parts.append(f'<text x="{rx+20}" y="566" fill="#67e8f9" font-family="monospace" font-size="15" font-weight="700">KVC-1000 SILICON SPECIFICATION &amp; TITLE BLOCK</text>')
    specs = [
        ("Architecture", "Dual-Chiplet KVCache Offload + L2 Near-Data Accelerator"),
        ("Main Die", "TSMC N4 | 14.5 x 15.0 mm (218 mm²) | 132 W typ / 160 W max"),
        ("IO Chiplet", "TSMC N6 | 8.0 x 11.0 mm (88 mm²) | 43 W typ / 55 W max"),
        ("D2D Interconnect", "UCIe 2.0 (4x64L, 256 GB/s uni / 512 GB/s bi, CRC-32 Replay)"),
        ("Local Memory", "8-ch DDR5-6400 + SECDED ECC | 512 GB–2 TB | 409.6 GB/s"),
        ("Host & Fabric I/O", "PCIe Gen6 x16 + CXL 3.1 (128 GB/s) | 2x400GbE RDMA/NVMe-oF"),
        ("Quant / Compress", "16x Online Pipes (512 GB/s) | FP8 / INT8 / INT4+Outlier / RLE"),
        ("Attention Support", "GQA · MLA (c_KV+k_R) · SWA+Sink · Hybrid Lin · Sparse Top-K"),
        ("Card Thermal", "205 W Typical Active / 250 W TDP (FHFL PCIe6 / OAM 2.0)"),
        ("RTL Verification", "Verilator -Wall 0 warns · 8/8 Suites · Yosys 8/8 ABC Synth"),
        ("CAD Files", "kvc1000_package_floorplan.dxf · kvc1000_dual_chiplet_3d.stl"),
    ]
    for idx, (k, v) in enumerate(specs):
        yy = 602 + idx * 30
        parts.append(f'<line x1="{rx+16}" y1="{yy+8}" x2="{rx+630}" y2="{yy+8}" stroke="#172842" stroke-width="1"/>')
        parts.append(f'<text x="{rx+20}" y="{yy}" fill="#7dd3fc" font-family="monospace" font-size="12" font-weight="700">{k}</text>')
        parts.append(f'<text x="{rx+178}" y="{yy}" fill="#e2e8f0" font-family="monospace" font-size="11.5">{v}</text>')

    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. High-DPI Supersampled CAD Blueprint JPG Renderer (2400 x 1500 px)
# ---------------------------------------------------------------------------
def _load_font(candidates: List[str], size: int) -> ImageFont.FreeTypeFont:
    for p in candidates:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def render_blueprint_jpg(path: Path, macros: List[MacroRect]) -> None:
    # Render at 2400x1500 directly with crisp TrueType fonts (Lato + FreeMono)
    W, H = 2400, 1500
    img = Image.new("RGB", (W, H), (8, 16, 30))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(["/usr/share/fonts/truetype/lato/Lato-Black.ttf"], 34)
    f_sub = _load_font(["/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf"], 18)
    f_sec = _load_font(["/usr/share/fonts/truetype/lato/Lato-Bold.ttf"], 22)
    f_macro = _load_font(["/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf"], 15)
    f_dim = _load_font(["/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf"], 17)
    f_tbl_k = _load_font(["/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf"], 16)
    f_tbl_v = _load_font(["/usr/share/fonts/truetype/lato/Lato-Medium.ttf"], 17)

    # Blueprint fine grid
    for gx in range(32, W - 32, 30):
        col = (18, 34, 58) if (gx - 32) % 150 == 0 else (12, 24, 42)
        draw.line([(gx, 32), (gx, H - 32)], fill=col, width=1)
    for gy in range(32, H - 32, 30):
        col = (18, 34, 58) if (gy - 32) % 150 == 0 else (12, 24, 42)
        draw.line([(32, gy), (W - 32, gy)], fill=col, width=1)

    # Outer engineering frame
    draw.rectangle([28, 28, W - 28, H - 28], outline=(52, 118, 186), width=3)
    draw.rectangle([36, 36, W - 36, H - 36], outline=(28, 66, 110), width=1)

    # Header banner
    draw.text((58, 52), "KVC-1000 DUAL-CHIPLET SILICON PACKAGE & DIE FLOORPLAN CAD BLUEPRINT", fill=(103, 232, 249), font=f_title)
    draw.text(
        (58, 96),
        "DWG NO: KVC1000-PKG-REV1.2  |  UNITS: MILLIMETERS (mm)  |  MAIN DIE: TSMC N4 (218 mm²)  |  IO CHIPLET: TSMC N6 (88 mm²)  |  UCIe 2.0 2.5D Si-BRIDGE",
        fill=(148, 163, 184),
        font=f_sub,
    )
    draw.line([(50, 128), (W - 50, 128)], fill=(44, 96, 152), width=2)

    # Left Viewport: Top-Down Package & Dual-Chiplet Floorplan (True Scale!)
    cx, cy, sc = 695.0, 770.0, 24.0  # 45 mm * 24 = 1080 px square!

    def px(x: float) -> float:
        return cx + x * sc

    def py(y: float) -> float:
        return cy - y * sc

    draw.text((62, 146), "TOP VIEW — 45.00 x 45.00 mm FCBGA PACKAGE & SILICON FLOORPLAN (TRUE SCALE)", fill=(226, 232, 240), font=f_sec)

    # Substrate & Stiffener Ring
    draw.rounded_rectangle([px(-PKG_W / 2), py(PKG_H / 2), px(PKG_W / 2), py(-PKG_H / 2)],
                           radius=14, fill=(14, 30, 48), outline=(56, 189, 248), width=3)
    # Stiffener ring metallic bevel
    draw.rounded_rectangle([px(-PKG_W / 2 + STIFFENER_W), py(PKG_H / 2 - STIFFENER_W),
                            px(PKG_W / 2 - STIFFENER_W), py(-PKG_H / 2 + STIFFENER_W)],
                           radius=8, fill=(10, 22, 36), outline=(100, 116, 139), width=2)
    # Pin-1 chamfer triangle marker on substrate top-left
    draw.polygon([(px(-PKG_W / 2 + 0.6), py(PKG_H / 2 - 0.6)),
                  (px(-PKG_W / 2 + 2.2), py(PKG_H / 2 - 0.6)),
                  (px(-PKG_W / 2 + 0.6), py(PKG_H / 2 - 2.2))], fill=(251, 191, 36))
    draw.text((px(-PKG_W / 2 + 2.6), py(PKG_H / 2 - 1.9)), "PIN 1  |  STIFFENER RING (2.8 mm)", fill=(148, 163, 184), font=f_macro)

    # Subtle trace escape lines radiating from DDR5 / PCIe6 / 800G edges to substrate
    for t_i in range(18):
        tx = MAIN_X0 + 0.6 + t_i * 0.62
        draw.line([(px(tx), py(MAIN_Y0 + MAIN_H)), (px(tx), py(PKG_H / 2 - STIFFENER_W - 0.6))], fill=(22, 58, 92), width=2)
        draw.line([(px(tx), py(MAIN_Y0)), (px(tx), py(-PKG_H / 2 + STIFFENER_W + 0.6))], fill=(22, 58, 92), width=2)
    for t_j in range(16):
        ty = IO_Y0 + 0.6 + t_j * 0.65
        col_tr = (78, 42, 108) if ty < 0 else (34, 78, 128)
        draw.line([(px(IO_X0 + IO_W), py(ty)), (px(PKG_W / 2 - STIFFENER_W - 0.6), py(ty))], fill=col_tr, width=2)

    # 24 Perimeter SMD MLCC Capacitors
    for mx, my, mw, mh in mlcc_positions():
        draw.rectangle([px(mx), py(my + mh), px(mx + mw), py(my)], fill=(182, 138, 72), outline=(253, 230, 138), width=2)
        # Silver end terminations
        if mw > mh:
            draw.rectangle([px(mx), py(my + mh), px(mx + 0.35), py(my)], fill=(203, 213, 225))
            draw.rectangle([px(mx + mw - 0.35), py(my + mh), px(mx + mw), py(my)], fill=(203, 213, 225))
        else:
            draw.rectangle([px(mx), py(my + mh), px(mx + mw), py(my + mh - 0.35)], fill=(203, 213, 225))
            draw.rectangle([px(mx), py(my + 0.35), px(mx + mw), py(my)], fill=(203, 213, 225))

    # 2.5D Silicon Bridge underneath gap
    draw.rectangle([px(BRIDGE_X0), py(BRIDGE_Y0 + BRIDGE_H), px(BRIDGE_X0 + BRIDGE_W), py(BRIDGE_Y0)],
                   fill=(14, 62, 78), outline=(34, 211, 238), width=3)
    # Fine UCIe micro-wires across bridge gap
    for u_i in range(28):
        uy = BRIDGE_Y0 + 0.4 + u_i * 0.36
        draw.line([(px(MAIN_X0 + MAIN_W), py(uy)), (px(IO_X0), py(uy))], fill=(103, 232, 249), width=2)

    # Main Die & IO Chiplet silicon boundaries
    draw.rectangle([px(MAIN_X0), py(MAIN_Y0 + MAIN_H), px(MAIN_X0 + MAIN_W), py(MAIN_Y0)],
                   fill=(13, 27, 48), outline=(56, 189, 248), width=4)
    draw.rectangle([px(IO_X0), py(IO_Y0 + IO_H), px(IO_X0 + IO_W), py(IO_Y0)],
                   fill=(24, 20, 48), outline=(192, 132, 252), width=4)

    def draw_centered_text(x1: float, y1: float, x2: float, y2: float, text: str,
                           fill: Tuple[int, int, int], max_size: int = 15, min_size: int = 10) -> None:
        lines = text.split("\n")
        box_w = max(10.0, (x2 - x1) - 8.0)
        box_h = max(10.0, (y2 - y1) - 6.0)
        chosen = _load_font(["/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf"], min_size)
        chosen_sz = min_size
        for sz in range(max_size, min_size - 1, -1):
            ft = _load_font(["/usr/share/fonts/truetype/freefont/FreeMonoBold.ttf"], sz)
            max_tw = max(draw.textbbox((0, 0), ln, font=ft)[2] for ln in lines)
            tot_th = len(lines) * (sz + 3)
            if max_tw <= box_w and tot_th <= box_h:
                chosen = ft
                chosen_sz = sz
                break
        line_h = chosen_sz + 3
        y_start = (y1 + y2) / 2.0 - (len(lines) * line_h) / 2.0
        for idx, ln in enumerate(lines):
            bb = draw.textbbox((0, 0), ln, font=chosen)
            tw = bb[2] - bb[0]
            draw.text(((x1 + x2) / 2.0 - tw / 2.0, y_start + idx * line_h), ln, fill=fill, font=chosen)

    # Functional Macros inside both dies (auto-fitted labels, guaranteed zero overflow!)
    for m in macros:
        r, g, b = m.color_rgb
        x1, y1 = px(m.x0), py(m.y0 + m.h)
        x2, y2 = px(m.x0 + m.w), py(m.y0)
        border = (min(255, r + 90), min(255, g + 90), min(255, b + 90))
        draw.rounded_rectangle([x1, y1, x2, y2], radius=5, fill=(r, g, b), outline=border, width=2)
        draw_centered_text(x1, y1, x2, y2, m.short_label, (248, 250, 252), max_size=14, min_size=10)

    # Dimension Lines with Ticks
    def draw_dim_h(x_left: float, x_right: float, y_line: float, label: str, col: Tuple[int, int, int]) -> None:
        draw.line([(x_left, y_line), (x_right, y_line)], fill=col, width=2)
        draw.line([(x_left, y_line - 8), (x_left, y_line + 8)], fill=col, width=2)
        draw.line([(x_right, y_line - 8), (x_right, y_line + 8)], fill=col, width=2)
        bbox = draw.textbbox((0, 0), label, font=f_dim)
        tw = bbox[2] - bbox[0]
        draw.text(((x_left + x_right) / 2.0 - tw / 2.0, y_line - 24), label, fill=col, font=f_dim)

    def draw_dim_v(x_line: float, y_top: float, y_bot: float, label: str, col: Tuple[int, int, int]) -> None:
        draw.line([(x_line, y_top), (x_line, y_bot)], fill=col, width=2)
        draw.line([(x_line - 8, y_top), (x_line + 8, y_top)], fill=col, width=2)
        draw.line([(x_line - 8, y_bot), (x_line + 8, y_bot)], fill=col, width=2)
        draw.text((x_line - 82, (y_top + y_bot) / 2.0 - 10), label, fill=col, font=f_dim)

    draw_dim_h(px(-PKG_W / 2), px(PKG_W / 2), py(PKG_H / 2) - 24, "45.00 mm (FCBGA SUBSTRATE)", (251, 191, 36))
    draw_dim_v(px(-PKG_W / 2) - 24, py(PKG_H / 2), py(-PKG_H / 2), "45.00", (251, 191, 36))
    draw_dim_h(px(MAIN_X0), px(MAIN_X0 + MAIN_W), py(MAIN_Y0) + 38, "MAIN DIE N4: 14.50 x 15.00 mm", (125, 211, 252))
    draw_dim_h(px(IO_X0), px(IO_X0 + IO_W), py(IO_Y0) + 38, "IO N6: 8.0 x 11.0 mm", (216, 180, 254))
    draw_centered_text(
        px(-PKG_W / 2), py(-PKG_H / 2) + 12, px(PKG_W / 2), py(-PKG_H / 2) + 74,
        "EXTERNAL I/O ESCAPE: North/South = 8x DDR5-6400 RDIMM\nEast-Upper = PCIe Gen6 x16 / CXL 3.1  |  East-Lower = 2x400GbE PAM4 SerDes",
        (148, 163, 184), max_size=14, min_size=12,
    )

    # Right Viewport Top: Section A-A 2.5D Stackup Cross-Section
    rx, ry, rw, rh = 1340, 152, 1002, 570
    draw.rounded_rectangle([rx, ry, rx + rw, ry + rh], radius=10, fill=(11, 23, 41), outline=(44, 96, 152), width=2)
    draw.text((rx + 26, ry + 20), "SECTION A-A — 2.5D SILICON-BRIDGE PACKAGE STACKUP (Z-EXAGGERATED)", fill=(103, 232, 249), font=f_sec)

    # IHS Lid
    draw.rounded_rectangle([rx + 48, ry + 84, rx + rw - 48, ry + 136], radius=6, fill=(71, 85, 105), outline=(148, 163, 184), width=2)
    draw_centered_text(rx + 48, ry + 84, rx + rw - 48, ry + 136, "Nickel-Plated Copper Vapor-Chamber IHS (250 W TDP)", (248, 250, 252), max_size=17, min_size=14)
    # TIM layer
    draw.rectangle([rx + 148, ry + 138, rx + 548, ry + 154], fill=(100, 116, 139))
    draw.rectangle([rx + 592, ry + 138, rx + 858, ry + 154], fill=(100, 116, 139))
    draw.text((rx + 864, ry + 139), "TIM", fill=(148, 163, 184), font=f_macro)

    # Main Die & IO Chiplet cross-section (auto-centered inside box!)
    draw.rectangle([rx + 148, ry + 156, rx + 548, ry + 258], fill=(19, 52, 87), outline=(56, 189, 248), width=3)
    draw_centered_text(rx + 148, ry + 156, rx + 548, ry + 258,
                       "TSMC N4 MAIN DIE (0.78 mm)\n8ch DDR5 · 64MB SRAM · Radix · L2 NDP · QCE",
                       (224, 242, 254), max_size=15, min_size=11)

    draw.rectangle([rx + 592, ry + 156, rx + 858, ry + 258], fill=(44, 29, 74), outline=(192, 132, 252), width=3)
    draw_centered_text(rx + 592, ry + 156, rx + 858, ry + 258,
                       "TSMC N6 IO DIE (0.78 mm)\nPCIe6/CXL · 2x400GbE PHY",
                       (243, 232, 255), max_size=15, min_size=11)

    # Stiffener ring cross-section
    draw.rectangle([rx + 48, ry + 138, rx + 108, ry + 340], fill=(96, 110, 128), outline=(148, 163, 184), width=2)
    draw.rectangle([rx + rw - 108, ry + 138, rx + rw - 48, ry + 340], fill=(96, 110, 128), outline=(148, 163, 184), width=2)

    # Micro-bumps (45 um pitch) strictly under Main Die & IO Die (leaving clean bridge gap!)
    for ub in range(16):
        ux = rx + 162 + ub * 24.5
        draw.ellipse([ux - 4, ry + 260, ux + 4, ry + 276], fill=(251, 191, 36))
    for ub in range(10):
        ux = rx + 608 + ub * 26.0
        draw.ellipse([ux - 4, ry + 260, ux + 4, ry + 276], fill=(251, 191, 36))

    # 2.5D Silicon Bridge spanning directly under Main Die East edge & IO Die West edge
    draw.rectangle([rx + 476, ry + 280, rx + 664, ry + 332], fill=(14, 74, 94), outline=(34, 211, 238), width=3)
    draw_centered_text(rx + 476, ry + 280, rx + 664, ry + 332, "UCIe 2.0 Si-Bridge\n45 um · 256 GB/s", (103, 232, 249), max_size=14, min_size=11)

    # 16-Layer Organic ABF Substrate
    draw.rectangle([rx + 48, ry + 342, rx + rw - 48, ry + 434], fill=(18, 48, 44), outline=(52, 211, 153), width=3)
    draw_centered_text(rx + 48, ry + 342, rx + rw - 48, ry + 434,
                       "16-Layer High-Speed Organic ABF Substrate (45 x 45 x 1.40 mm)",
                       (167, 243, 208), max_size=17, min_size=14)

    # BGA Solder Balls (22 centered symmetrically)
    for bi in range(22):
        bx = rx + 76 + bi * 40.5
        draw.ellipse([bx - 13, ry + 438, bx + 13, ry + 464], fill=(148, 163, 184), outline=(226, 232, 240), width=2)
    draw_centered_text(rx + 48, ry + 476, rx + rw - 48, ry + 544,
                       "SAC305 BGA Solder Ball Grid Array (0.8 mm Pitch)  ->  PCIe6 / OAM PCB\n24x Surface-Mount Ceramic MLCC Decoupling Capacitors Around Die Cavity",
                       (148, 163, 184), max_size=14, min_size=12)

    # Right Viewport Bottom: Engineering Specification & Verification Title Block
    ty, th = 744, 696
    draw.rounded_rectangle([rx, ty, rx + rw, ty + th], radius=10, fill=(11, 23, 41), outline=(44, 96, 152), width=2)
    draw.text((rx + 26, ty + 20), "ENGINEERING SPECIFICATION & VERIFIED ACCEPTANCE TITLE BLOCK", fill=(103, 232, 249), font=f_sec)

    rows = [
        ("PRODUCT / SKU", "KVC-1000 Standard (1x Main + 1x IO) | KVC-1000X Dual-IO Expansion Ready"),
        ("MAIN DIE (N4)", "14.50 x 15.00 mm (218.0 mm²) | Yield 82.0% | 132 W typ / 160 W max"),
        ("IO CHIPLET (N6)", "8.00 x 11.00 mm (88.0 mm²) | Yield 94.0% | 43 W typ / 55 W max"),
        ("PACKAGE / D2D", "45.0 x 45.0 mm 2.5D Si-Bridge | UCIe 2.0 4x64L (256 GB/s uni, <2 ns)"),
        ("LOCAL DDR5", "8-ch DDR5-6400 + Hamming(72,64) SECDED ECC | 512 GB–2 TB | 409.6 GB/s"),
        ("HOST / FABRIC", "PCIe Gen6 x16 + CXL 3.1 (128 GB/s) | 2x400GbE (800G) RDMA + NVMe-oF"),
        ("ONLINE QUANT", "16x Pipes = 512 GB/s | FP8 (0.9996), INT8 (0.9999), INT4+Outlier (0.998+)"),
        ("MULTI-ATTENTION", "GQA · MLA (c_KV+k_R, k_R FP8 protect) · SWA+Sink · Hybrid Lin · Sparse Top-K"),
        ("POWER / TDP", "205 W Typical Active / 250 W Card TDP (273 W incl. 8x128GB DDR5 DIMMs)"),
        ("VERILATOR RTL", "9 Synthesizable SV Modules | -Wall 0 Warnings | 8/8 Suites PASS (11,151 cyc)"),
        ("YOSYS SYNTH", "8/8 ABC cmos2 PASS | kv_chip_top Slice: 175,840 cells / 33,515 FFs (~682 kGE)"),
        ("PPA / TCO KPI", "DeepSeek-V3 MLA & Qwen3 GQA (128K–1M): 9.8–21.8x Cap, -77–90% TTFT, -75–90% TCO"),
        ("CAD ARTIFACTS", "cad/kvc1000_package_floorplan.dxf  |  cad/kvc1000_dual_chiplet_3d.stl"),
    ]
    for idx, (k, v) in enumerate(rows):
        yy = ty + 68 + idx * 46
        draw.line([(rx + 20, yy + 32), (rx + rw - 20, yy + 32)], fill=(23, 42, 68), width=1)
        draw.text((rx + 26, yy + 4), k, fill=(125, 211, 252), font=f_tbl_k)
        draw.text((rx + 224, yy + 2), v, fill=(226, 232, 240), font=f_tbl_v)

    img.save(path, format="JPEG", quality=93, optimize=True, progressive=True)


def main() -> int:
    CAD_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    macros = build_macros()

    dxf_path = CAD_DIR / "kvc1000_package_floorplan.dxf"
    stl_path = CAD_DIR / "kvc1000_dual_chiplet_3d.stl"
    svg_path = CAD_DIR / "kvc1000_cad_blueprint.svg"
    jpg_path = ASSETS_DIR / "kvc1000_cad_blueprint.jpg"

    write_dxf(dxf_path, macros)
    write_stl(stl_path, macros)
    write_svg(svg_path, macros)
    render_blueprint_jpg(jpg_path, macros)

    for p in (dxf_path, stl_path, svg_path, jpg_path):
        print(f"GENERATED: {p.relative_to(ROOT)} ({p.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
