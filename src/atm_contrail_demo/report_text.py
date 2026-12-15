"""Long-form text of the HTML report: the pedagogical "How it works" section and the
technical appendices.

Every function returns an HTML fragment. Figures of the run are read from the summary
dict built by :mod:`atm_contrail_demo.pipeline` (``RunResult.summary``), so the text
always matches the numbers shown in the key-figure tiles. Diagrams are inline SVG drawn
here, in the brand colours, with no external image or script.

Scientific statements are those of the cited literature and of the pycontrails
implementation actually used by the pipeline; the references are listed in
:func:`appendices` (appendix I).
"""

from __future__ import annotations

import html
import math

from .avoidance import (
    AGWP20_CO2_W_M2_YR_PER_KG,
    AGWP100_CO2_W_M2_YR_PER_KG,
    CO2_EF_J_PER_KG_CO2,
    CONTRAIL_EFFICACY_LEE2021,
    EARTH_SURFACE_M2,
    MAX_FL_BY_TYPE,
    SECONDS_PER_YEAR,
)
from .contrails import CO2_PER_KG_FUEL

NAVY, CYAN, YELLOW, PURPLE = "#203D52", "#3ECFD9", "#FFCC49", "#B077DD"
MUTED, SOFT, LINE, PANEL = "#5A7386", "#8FA3B5", "#E3EAF0", "#F4F7F9"
CYAN_PALE, PURPLE_PALE, YELLOW_PALE = "#E2F7F9", "#F1E7FA", "#FFF5DB"

#: Ratio of effective to plain radiative forcing of contrail cirrus (Lee et al., 2021).
CONTRAIL_ERF_RF_RATIO = CONTRAIL_EFFICACY_LEE2021

#: Anchors of the table of contents, in page order: (id, title, is_appendix).
SECTIONS: list[tuple[str, str]] = [
    ("key-figures", "Key figures"),
    ("robustness", "How robust are these numbers?"),
    ("how-it-works", "How it works"),
    ("results-map", "Where flights were moved"),
    ("results-offsets", "Chosen level changes"),
    ("results-sectors", "Most affected sectors"),
    ("results-top", "Top 10 sectors"),
    ("method", "Method and limits"),
]
APPENDICES: list[tuple[str, str]] = [
    ("appendix-a", "Contrail model"),
    ("appendix-b", "Climate metric"),
    ("appendix-c", "Avoidance algorithm"),
    ("appendix-d", "Traffic model"),
    ("appendix-e", "Sector load"),
    ("appendix-f", "Data and outputs"),
    ("appendix-g", "Validation and tests"),
    ("appendix-h", "Limits and next steps"),
    ("appendix-i", "References"),
]

CSS = """
html{scroll-behavior:smooth}
h2,h3,[id^="ref-"]{scroll-margin-top:16px}
.note a{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--cyan)}
nav.toc{background:var(--panel);border-radius:12px;padding:18px 24px;margin:28px 0 8px;
 display:grid;grid-template-columns:1fr 1fr;gap:4px 40px;font-size:.92rem}
nav.toc .h{color:var(--muted);font-size:.78rem;letter-spacing:.06em;text-transform:uppercase;margin-bottom:6px}
nav.toc ol{margin:0;padding-left:22px}nav.toc li{margin-bottom:3px}
nav.toc ol.app{list-style:upper-alpha}
nav.toc a,.prose a{color:var(--ink);text-decoration:none;border-bottom:1px solid var(--cyan)}
nav.toc a:hover,.prose a:hover{border-bottom-color:var(--purple)}
@media (max-width:720px){nav.toc{grid-template-columns:1fr}}
.prose{max-width:820px}
.prose p{margin:0 0 14px}
h3{font-size:1.05rem;font-weight:400;margin:38px 0 10px;color:var(--ink)}
h3 .n{display:inline-block;min-width:26px;height:26px;line-height:26px;border-radius:13px;text-align:center;
 background:var(--cyan);color:#fff;font-size:.85rem;margin-right:10px}
h4{font-size:.95rem;font-weight:400;color:var(--muted);margin:22px 0 6px;text-transform:uppercase;
 letter-spacing:.05em}
figure.dg{margin:18px 0 26px;padding:18px 18px 10px;background:#fff;border:1px solid var(--line);border-radius:12px;
 max-width:820px}
figure.dg svg{width:100%;height:auto;display:block}
figure.dg figcaption{color:var(--muted);font-size:.85rem;margin-top:8px}
.eq{background:var(--panel);border-left:3px solid var(--yellow);border-radius:6px;padding:10px 16px;margin:10px 0 16px;
 font-family:"Cambria Math","STIX Two Math","Times New Roman",serif;font-size:1.05rem;overflow-x:auto;max-width:820px}
.eq .w{font-family:"Varela Round",system-ui,sans-serif;font-size:.8rem;color:var(--muted);display:block;margin-top:4px}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:14px 0 22px}
.chips span{background:var(--panel);border-radius:16px;padding:5px 14px;font-size:.85rem;color:var(--ink)}
.chips span b{color:var(--cyan);font-weight:400;margin-right:6px}
.key{background:var(--panel);border-radius:12px;padding:14px 20px;margin:14px 0 18px;max-width:820px}
.key b{color:var(--ink)}
pre.code{background:#1B3446;color:#E8F1F6;border-radius:10px;padding:16px 18px;font-size:.82rem;line-height:1.5;
 overflow-x:auto;max-width:820px;font-family:ui-monospace,"SFMono-Regular",Menlo,Consolas,monospace}
section.appendix{border-top:1px solid var(--line);margin-top:48px}
section.appendix h2{margin-top:36px}
table.plain{max-width:820px;margin:8px 0 18px}
table.plain td,table.plain th{text-align:left}
ol.refs li{margin-bottom:10px}
.appendix-title{font-size:1.5rem;margin:72px 0 0;color:var(--ink);font-weight:400}
.appendix-title+section.appendix{border-top:0;margin-top:0}
p.sub{font-size:1rem;color:var(--muted);margin:0 0 16px;max-width:820px}
p.sub b{color:var(--ink);font-weight:400;border-bottom:2px solid var(--yellow)}
table.sens{max-width:1040px;margin:8px 0 18px}
table.sens th:nth-child(n+2),table.sens td:nth-child(n+2){text-align:right}
table.sens tr.grp td{background:#fff;color:var(--muted);font-size:.78rem;letter-spacing:.05em;
 text-transform:uppercase;padding-top:18px;border-bottom:1px solid var(--line)}
table.sens tr.main td{color:var(--ink);font-weight:700}
table.sens td.na{color:var(--soft)}
"""


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _pj(joules: float, signed: bool = False) -> str:
    """Petajoules with extra precision for small samples."""
    v = joules / 1e15
    if 0 < abs(v) < 1:
        return f"{v:+.3g} PJ" if signed else f"{v:.3g} PJ"
    return f"{v:+.1f} PJ" if signed else f"{v:.1f} PJ"


def _n(x) -> str:
    return f"{int(round(x)):,}"


def _figure(svg: str, caption: str) -> str:
    return f'<figure class="dg">{svg}<figcaption>{caption}</figcaption></figure>'


def _svg(w: int, h: int, body: str, label: str) -> str:
    return (
        f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{html.escape(label)}" '
        f'xmlns="http://www.w3.org/2000/svg" font-family="Varela Round, system-ui, sans-serif">'
        f"{body}</svg>"
    )


def _text(x, y, s, size=12, fill=NAVY, anchor="start", extra="") -> str:
    return (
        f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
        f'text-anchor="{anchor}" {extra}>{s}</text>'
    )


def _arrow_defs() -> str:
    marks = "".join(
        f'<marker id="ah-{name}" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
        for name, c in (("n", NAVY), ("y", "#E0A800"), ("p", PURPLE), ("c", CYAN), ("m", MUTED))
    )
    return f"<defs>{marks}</defs>"


def _plane(x: float, y: float, scale: float = 1.0, fill: str = NAVY) -> str:
    """Side view of an airliner, nose to the right, centred on (x, y)."""
    s = scale
    return (
        f'<g transform="translate({x},{y}) scale({s})" fill="{fill}">'
        '<path d="M-26,-2 C-20,-4 14,-4 22,-3 C27,-2 29,0 27,2 C24,3 -18,3 -24,2 Z"/>'
        '<path d="M-24,-1 L-31,-11 L-26,-11 L-17,-2 Z"/>'
        '<path d="M-4,1 L-12,8 L-7,8 L6,1 Z" opacity=".85"/>'
        "</g>"
    )


# ---------------------------------------------------------------------------
# Diagrams
# ---------------------------------------------------------------------------


def _e_liq(t_c: float) -> float:
    """Saturation vapour pressure over liquid water [Pa] (Magnus form, WMO 2008)."""
    return 611.2 * math.exp(17.62 * t_c / (243.12 + t_c))


def _e_ice(t_c: float) -> float:
    """Saturation vapour pressure over ice [Pa] (Magnus form, WMO 2008)."""
    return 611.2 * math.exp(22.46 * t_c / (272.62 + t_c))


def svg_mixing_diagram() -> str:
    """Schmidt-Appleman diagram: saturation curves, mixing line, persistence zone."""
    w, h = 760, 360
    x0, x1, y0, y1 = 70, 520, 30, 310  # plot box
    tmin, tmax, emax = -62.0, -36.0, 20.0
    sx = lambda t: x0 + (t - tmin) / (tmax - tmin) * (x1 - x0)  # noqa: E731
    sy = lambda e: y1 - e / emax * (y1 - y0)  # noqa: E731

    def curve(f, t_hi=tmax) -> str:
        pts = []
        t = tmin
        while t <= t_hi + 1e-9:
            e = f(t)
            if e > emax:
                break
            pts.append(f"{sx(t):.1f},{sy(e):.1f}")
            t += 0.25
        return " ".join(pts)

    liq = curve(_e_liq)
    ice = curve(_e_ice)
    # Region between ice and liquid saturation: ice-supersaturated, below water saturation.
    region_top = [(sx(t), sy(min(_e_liq(t), emax))) for t in _frange(tmin, tmax, 0.25)]
    region_bot = [(sx(t), sy(min(_e_ice(t), emax))) for t in _frange(tmax, tmin, -0.25)]
    region = " ".join(f"{a:.1f},{b:.1f}" for a, b in region_top + region_bot)

    # Mixing line, slope G = 1.64 Pa/K (kerosene, 250 hPa, overall efficiency 0.3),
    # through an ambient point at -55 C and RHi = 115 %.
    g = 1.64
    ta, ea = -55.0, 1.15 * _e_ice(-55.0)
    t_end = ta + (emax - ea) / g
    tb, eb = -52.0, 0.55 * _e_ice(-52.0)
    tb_end = tb + (emax - eb) / g

    grid = ""
    for t in range(-60, -35, 5):
        grid += f'<line x1="{sx(t):.1f}" y1="{y0}" x2="{sx(t):.1f}" y2="{y1}" stroke="{LINE}"/>'
        grid += _text(sx(t), y1 + 18, f"{t}", 11, MUTED, "middle")
    for e in range(0, 21, 5):
        grid += f'<line x1="{x0}" y1="{sy(e):.1f}" x2="{x1}" y2="{sy(e):.1f}" stroke="{LINE}"/>'
        grid += _text(x0 - 8, sy(e) + 4, f"{e}", 11, MUTED, "end")

    body = (
        _arrow_defs()
        + grid
        + f'<polygon points="{region}" fill="{CYAN_PALE}"/>'
        + f'<polyline points="{liq}" fill="none" stroke="{NAVY}" stroke-width="2.2"/>'
        + f'<polyline points="{ice}" fill="none" stroke="{CYAN}" stroke-width="2.2"/>'
        + f'<line x1="{sx(ta):.1f}" y1="{sy(ea):.1f}" x2="{sx(t_end):.1f}" y2="{sy(emax):.1f}" '
        f'stroke="{PURPLE}" stroke-width="2.2" stroke-dasharray="6 4"/>'
        + f'<line x1="{sx(tb):.1f}" y1="{sy(eb):.1f}" x2="{sx(tb_end):.1f}" y2="{sy(emax):.1f}" '
        f'stroke="{SOFT}" stroke-width="1.6" stroke-dasharray="3 4"/>'
        + f'<circle cx="{sx(ta):.1f}" cy="{sy(ea):.1f}" r="6" fill="{PURPLE}"/>'
        + f'<circle cx="{sx(tb):.1f}" cy="{sy(eb):.1f}" r="6" fill="#fff" stroke="{SOFT}" stroke-width="2"/>'
        + _text(sx(ta) + 10, sy(ea) + 16, "A", 13, PURPLE)
        + _text(sx(tb) + 10, sy(eb) + 4, "B", 13, MUTED)
        + _text((x0 + x1) / 2, y1 + 38, "air temperature (°C)", 12, MUTED, "middle")
        + _text(18, (y0 + y1) / 2, "water vapour pressure (Pa)", 12, MUTED, "middle",
                f'transform="rotate(-90 18 {(y0 + y1) / 2})"')
        # Legend / explanation column.
        + f'<line x1="545" y1="34" x2="575" y2="34" stroke="{NAVY}" stroke-width="2.2"/>'
        + _text(582, 38, "liquid water saturation", 12, NAVY)
        + f'<line x1="545" y1="56" x2="575" y2="56" stroke="{CYAN}" stroke-width="2.2"/>'
        + _text(582, 60, "ice saturation (RHi = 100 %)", 12, NAVY)
        + f'<rect x="549" y="71" width="22" height="14" fill="{CYAN_PALE}" stroke="{CYAN}"/>'
        + _text(582, 82, "ice-supersaturated air", 12, NAVY)
        + f'<line x1="545" y1="104" x2="575" y2="104" stroke="{PURPLE}" stroke-width="2.2" stroke-dasharray="6 4"/>'
        + _text(582, 108, "mixing lines (slope G):", 12, NAVY)
        + _text(582, 126, "exhaust diluting into", 12, MUTED)
        + _text(582, 144, "the ambient air", 12, MUTED)
        + _text(545, 176, "Both lines cross liquid saturation:", 12, NAVY)
        + _text(545, 194, "droplets form and freeze,", 12, MUTED)
        + _text(545, 212, "a contrail appears.", 12, MUTED)
        + f'<circle cx="551" cy="238" r="5" fill="{PURPLE}"/>'
        + _text(562, 242, "A: RHi 115 %, inside it:", 12, NAVY)
        + _text(562, 260, "the contrail persists.", 12, MUTED)
        + f'<circle cx="551" cy="284" r="5" fill="#fff" stroke="{SOFT}" stroke-width="2"/>'
        + _text(562, 288, "B: RHi 55 %, too dry: the", 12, NAVY)
        + _text(562, 306, "ice sublimates in minutes.", 12, MUTED)
    )
    return _svg(w, h, body, "Schmidt-Appleman mixing diagram")


def _frange(a: float, b: float, step: float):
    n = int(round((b - a) / step))
    return [a + i * step for i in range(n + 1)]


def svg_radiation() -> str:
    """Day and night radiative effect of a contrail."""
    w, h = 760, 300

    def panel(ox: float, day: bool) -> str:
        pw = 350
        out = f'<rect x="{ox}" y="10" width="{pw}" height="280" rx="12" fill="{YELLOW_PALE if day else "#E9EEF3"}"/>'
        out += _text(ox + 16, 34, "Daytime" if day else "Night-time", 14, NAVY)
        # Ground.
        out += f'<rect x="{ox}" y="246" width="{pw}" height="44" rx="0" fill="{"#D7E6C8" if day else "#C9D3DC"}"/>'
        out += f'<path d="M{ox},290 L{ox + pw},290" stroke="{LINE}"/>'
        out += _text(ox + pw / 2, 276, "Earth surface", 11, MUTED, "middle")
        # Contrail.
        out += f'<ellipse cx="{ox + 175}" cy="132" rx="110" ry="13" fill="#fff" stroke="{SOFT}" stroke-width="1.5"/>'
        out += _text(ox + 175, 112, "contrail cirrus", 11, MUTED, "middle")
        # Longwave: up from ground, part blocked and re-emitted down.
        for dx in (-60, 0, 60):
            x = ox + 175 + dx
            out += (
                f'<path d="M{x},240 q6,-12 0,-24 q-6,-12 0,-24 q6,-12 0,-24 q-6,-6 0,-12" '
                f'fill="none" stroke="{PURPLE}" stroke-width="2.2" marker-end="url(#ah-p)"/>'
            )
            out += f'<path d="M{x + 20},152 L{x + 20},192" stroke="{PURPLE}" stroke-width="2" stroke-dasharray="4 3" marker-end="url(#ah-p)"/>'
        out += _text(ox + 300, 214, "heat", 11, PURPLE, "middle")
        out += _text(ox + 300, 228, "trapped", 11, PURPLE, "middle")
        if day:
            out += f'<circle cx="{ox + 44}" cy="64" r="16" fill="{YELLOW}"/>'
            out += f'<path d="M{ox + 64},70 L{ox + 128},118" stroke="#E0A800" stroke-width="2.4" marker-end="url(#ah-y)"/>'
            out += f'<path d="M{ox + 136},118 L{ox + 196},62" stroke="#E0A800" stroke-width="2.4" marker-end="url(#ah-y)"/>'
            out += _text(ox + 205, 58, "sunlight reflected", 11, "#B98A00")
            out += _text(ox + 205, 72, "to space: cooling", 11, "#B98A00")
        else:
            out += f'<path d="M{ox + 300},40 a14,14 0 1,0 10,24 a11,11 0 1,1 -10,-24 z" fill="{SOFT}"/>'
            out += _text(ox + 16, 58, "no sunlight to reflect:", 11, MUTED)
            out += _text(ox + 16, 72, "only the warming term is left", 11, MUTED)
        return out

    body = _arrow_defs() + panel(10, True) + panel(400, False)
    return _svg(w, h, body, "Contrail radiative effect by day and by night")


def svg_energy_forcing() -> str:
    """EF as RF integrated over the contrail's area and life."""
    w, h = 760, 190
    body = _arrow_defs()
    body += f'<line x1="40" y1="150" x2="630" y2="150" stroke="{MUTED}" stroke-width="1.5" marker-end="url(#ah-m)"/>'
    body += _text(630, 172, "contrail age", 11, MUTED, "end")
    stages = [(80, 22, 6, "10 min"), (200, 50, 12, "1 h"), (355, 85, 20, "4 h"), (535, 92, 28, "8 h")]
    for i, (x, rx, ry, lab) in enumerate(stages):
        op = 0.95 - 0.15 * i
        body += f'<ellipse cx="{x}" cy="80" rx="{rx}" ry="{ry}" fill="{PURPLE}" fill-opacity="{op * 0.35:.2f}" stroke="{PURPLE}" stroke-opacity="{op:.2f}"/>'
        body += f'<line x1="{x}" y1="146" x2="{x}" y2="154" stroke="{MUTED}"/>'
        body += _text(x, 170, lab, 11, MUTED, "middle")
    body += _text(80, 50, "narrow, dense", 11, NAVY, "middle")
    body += _text(535, 30, "wide, thin, then sublimates", 11, NAVY, "middle")
    body += f'<rect x="648" y="28" width="108" height="104" rx="10" fill="{PANEL}"/>'
    body += _text(702, 54, "add up", 12, NAVY, "middle")
    body += _text(702, 74, "W/m² × m² × s", 12, PURPLE, "middle")
    body += _text(702, 94, "= joules", 12, NAVY, "middle")
    body += _text(702, 116, "(energy forcing)", 11, MUTED, "middle")
    return _svg(w, h, body, "Energy forcing: radiative forcing integrated over area and lifetime")


def svg_avoidance() -> str:
    """Vertical cross-section: an ISSR layer and a 2,000 ft trapezoid around it."""
    w, h = 760, 300
    x0, x1 = 80, 730
    fl = lambda f: 250 - (f - 300) * 4.0  # noqa: E731  # FL to y (pixels)
    body = _arrow_defs()
    # ISSR layer, FL335-FL355, between x=290 and 560.
    body += f'<rect x="290" y="{fl(356):.0f}" width="270" height="{fl(334) - fl(356):.0f}" rx="18" fill="{CYAN_PALE}" stroke="{CYAN}" stroke-dasharray="5 4"/>'
    body += _text(425, fl(356) - 8, "ice-supersaturated layer (a few hundred metres deep)", 11, "#1FA9B3", "middle")
    for f in (310, 320, 330, 340, 350, 360):
        body += f'<line x1="{x0}" y1="{fl(f)}" x2="{x1}" y2="{fl(f)}" stroke="{LINE}"/>'
        body += _text(x0 - 10, fl(f) + 4, f"FL{f}", 11, MUTED, "end")
    # Baseline at FL340 with contrail inside the layer.
    body += f'<line x1="{x0}" y1="{fl(340)}" x2="{x1}" y2="{fl(340)}" stroke="{NAVY}" stroke-width="2.2"/>'
    body += f'<rect x="290" y="{fl(340) - 4}" width="270" height="8" rx="4" fill="{PURPLE}" fill-opacity=".55"/>'
    body += _text(x1, fl(340) - 10, "planned level FL340", 11, NAVY, "end")
    body += _text(425, fl(340) + 22, "persistent warming contrail", 11, PURPLE, "middle")
    # Alternative: descend 2,000 ft before the layer, climb back after.
    xs, xe = 250, 600  # window +-margin
    body += (
        f'<path d="M{x0},{fl(340)} L{xs - 40},{fl(340)} L{xs},{fl(320)} L{xe},{fl(320)} '
        f'L{xe + 60},{fl(340)} L{x1},{fl(340)}" fill="none" stroke="{CYAN}" stroke-width="2.6" '
        'stroke-linejoin="round"/>'
    )
    body += _text(425, fl(320) + 20, "alternative: FL320 under the layer, no persistent contrail", 11, "#1FA9B3", "middle")
    body += f'<path d="M{xs - 54},{fl(340) - 2} L{xs - 54},{fl(320) + 2}" stroke="{MUTED}" marker-start="url(#ah-m)" marker-end="url(#ah-m)"/>'
    body += _text(xs - 60, fl(330) + 4, "2,000 ft", 11, MUTED, "end")
    body += _text(xs - 20, fl(316) + 26, "descent 1,500 ft/min", 10, MUTED, "middle")
    body += _text(xe + 30, fl(316) + 26, "climb 1,000 ft/min", 10, MUTED, "middle")
    body += f'<line x1="290" y1="{fl(310) + 18}" x2="560" y2="{fl(310) + 18}" stroke="{YELLOW}" stroke-width="3"/>'
    body += f'<line x1="{xs}" y1="{fl(310) + 18}" x2="290" y2="{fl(310) + 18}" stroke="{YELLOW}" stroke-width="3" stroke-dasharray="3 3"/>'
    body += f'<line x1="560" y1="{fl(310) + 18}" x2="{xe}" y2="{fl(310) + 18}" stroke="{YELLOW}" stroke-width="3" stroke-dasharray="3 3"/>'
    body += _text(425, fl(310) + 36, "avoidance window = contrail segment + 5 min margins", 11, "#B98A00", "middle")
    body += _plane(x0 + 20, fl(340) - 1, 0.8)
    return _svg(w, h, body, "Flight-level change around an ice-supersaturated layer")


def svg_network() -> str:
    """Moved flights add entries to the layer below: a sector goes over capacity."""
    w, h = 760, 290

    def block(ox: float, title: str, loads: list[list[int]], cap: int, moved: bool) -> str:
        out = _text(ox + 137, 22, title, 13, NAVY, "middle")
        layers = ["FL370-410", "FL330-370", "FL290-330"]
        for r, row in enumerate(loads):
            y = 40 + r * 70
            out += _text(ox - 6, y + 38, layers[r], 10, MUTED, "end")
            for c, v in enumerate(row):
                x = ox + c * 70
                over = v > cap
                fill = PURPLE_PALE if over else (CYAN_PALE if v >= cap - 2 else PANEL)
                stroke = PURPLE if over else LINE
                out += f'<rect x="{x}" y="{y}" width="64" height="62" rx="8" fill="{fill}" stroke="{stroke}" stroke-width="{2 if over else 1}"/>'
                out += _text(x + 32, y + 34, str(v), 18, PURPLE if over else NAVY, "middle")
                out += _text(x + 32, y + 52, "entries/h", 9, MUTED, "middle")
        if moved:
            for c in (1, 2):
                x = ox + c * 70 + 57
                out += (
                    f'<path d="M{x},{110 + 30} L{x},{180 + 24}" fill="none" stroke="{CYAN}" '
                    'stroke-width="2.4" marker-end="url(#ah-c)"/>'
                )
        return out

    base = [[9, 12, 10, 7], [14, 15, 14, 11], [8, 13, 12, 6]]
    after = [[9, 12, 10, 7], [14, 12, 11, 11], [8, 16, 15, 6]]
    body = _arrow_defs() + block(90, "Baseline", base, 15, False) + block(470, "With avoidance", after, 15, True)
    body += _text(380, 280, "Capacity: 15 entries/h per sector. Three flights per hour move down from each of two middle-layer "
                  "sectors: one lower sector goes over capacity.", 11, MUTED, "middle")
    return _svg(w, h, body, "Sector load before and after moving flights between layers")


# ---------------------------------------------------------------------------
# Table of contents
# ---------------------------------------------------------------------------


def toc() -> str:
    """Table of contents linking the main sections and the appendices."""
    main = "".join(f'<li><a href="#{i}">{html.escape(t)}</a></li>' for i, t in SECTIONS)
    app = "".join(f'<li><a href="#{i}">{html.escape(t)}</a></li>' for i, t in APPENDICES)
    return (
        '<nav class="toc" id="toc" aria-label="Contents">'
        f'<div><div class="h">Report</div><ol>{main}</ol></div>'
        f'<div><div class="h">Appendices</div><ol class="app">{app}</ol></div>'
        "</nav>"
    )


# ---------------------------------------------------------------------------
# How it works
# ---------------------------------------------------------------------------


def _figures(s: dict) -> dict:
    """Derived figures of the run used in the text."""
    a, c, sec = s["avoidance"], s["contrails"], s["sectors"]
    k = a.get("co2_ef_J_per_kg_co2", CO2_EF_J_PER_KG_CO2)
    co2_before = a["net_before_J"] - a["contrail_ef_before_J"]
    return {
        "n": s["n_flights"],
        "forming": c["n_flights_forming_contrails"],
        "warming": c["n_flights_warming"],
        "rerouted": a["n_rerouted"],
        "share": 100 * a["share_rerouted"],
        "ef0": a["contrail_ef_before_J"],
        "ef1": a["contrail_ef_after_J"],
        "fuel0_t": a["fuel_before_kg"] / 1000,
        "dfuel_t": a["extra_fuel_kg"] / 1000,
        "dfuel_pct": a["extra_fuel_pct"],
        "co2_ef0": co2_before,
        "dco2_ef": a["extra_fuel_kg"] * CO2_PER_KG_FUEL * k,
        "net0": a["net_before_J"],
        "net1": a["net_after_J"],
        "net_pct": 100 * a["net_change_J"] / a["net_before_J"] if a["net_before_J"] else 0.0,
        "ov0": sec["n_overloaded_sector_hours_baseline"],
        "ov1": sec["n_overloaded_sector_hours_scenario"],
        "new": sec["newly_overloaded"],
        "resolved": sec["resolved_overloaded"],
        "d_entries": sec["total_entries_delta"],
        "n_sectors": sec["n_sectors"],
        "length_km": c.get("total_length_km", 0.0),
        "k": k,
        "warm0": a.get("warming_ef_before_J", 0.0),
        "warm_removed": a.get("warming_ef_removed_J", 0.0),
        "warm_pct": (100 * a.get("warming_ef_removed_J", 0.0) / a["warming_ef_before_J"]
                     if a.get("warming_ef_before_J") else 0.0),
    }


def sens_ranges(s: dict) -> dict | None:
    """Ranges of the sensitivity cases (see :mod:`.sensitivity`), or None if absent."""
    sens = s.get("sensitivity")
    return sens["ranges"] if sens else None


def fmt_range(lo: float, hi: float, fmt: str = "{:,.0f}", unit: str = "") -> str:
    """'lo to hi unit', or a single value when both ends round the same."""
    a, b = fmt.format(lo), fmt.format(hi)
    return f"{a}{unit}" if a == b else f"{a} to {b}{unit}"


def _pj_abs(joules: float) -> str:
    return _pj(abs(joules))


def _fixed_plan_table(metric: list[dict], moved: int) -> str:
    """Compare plans under the same metric within each row."""
    if not moved:
        return ""
    rows = "".join(
        f"<tr><td>{html.escape(case['label'])}</td>"
        f"<td>{case['net_change_J'] / 1e12:+.5g}</td>"
        f"<td>{case['fixed_plan_net_change_J'] / 1e12:+.5g}</td>"
        f"<td>{int(case['fixed_plan_worse_flights']):,} / {moved:,}</td></tr>"
        for case in metric
    )
    return f"""
<h3>Do the same moves still help?</h3>
<div class="prose"><p>The planner can always keep the original altitude, so choosing
again for each metric cannot raise its modelled cost. For a separate check, we keep
the {_n(moved)} moves from the main plan and change only the climate weights.
Each row compares both plans with the original traffic using the same weights.
Negative values indicate a lower climate cost. The final column counts moves that
increase the cost of the individual flight.</p></div>
<table class="sens"><tr><th>Climate metric</th><th>Re-optimised change (TJ)</th>
<th>Fixed plan change (TJ)</th><th>Worse than baseline</th></tr>{rows}</table>
<p class="note">These scenarios use the same weather and model predictions.
They do not measure forecast error or statistical confidence.</p>"""


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------


def robustness(s: dict) -> str:
    """Section "How robust are these numbers?": sensitivity table and reading."""
    head = '<h2 class="y" id="robustness">How robust are these numbers?</h2>'
    sens = s.get("sensitivity")
    if not sens:
        return head + '<div class="empty">No sensitivity analysis was run.</div>'
    rg = sens["ranges"]
    cases = sens["cases"]
    f = _figures(s)
    busy = sens.get("busy_capacity", 10)

    def cell(v, fmt) -> str:
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return '<td class="na">as main</td>'
        return f"<td>{fmt(v)}</td>"

    rows = []
    group = None
    for c in cases:
        if c["group"] != group:
            group = c["group"]
            note = {
                "climate metric": "climate metric: changes which flights are moved",
                "capacity rule": "capacity rule: same moved flights, other capacities",
                "sector geometry": "sector geometry, using the main capacity rule",
            }.get(group, group)
            rows.append(f'<tr class="grp"><td colspan="8">{html.escape(note)}</td></tr>')
        cls = ' class="main"' if c["main"] else ""
        rows.append(
            f"<tr{cls}><td>{html.escape(c['label'])}</td>"
            + cell(c["n_rerouted"], lambda v: f"{int(v):,}")
            + cell(c["warming_ef_removed_J"], _pj)
            + cell(c["extra_fuel_pct"], lambda v: f"{v:+.3f}%")
            + cell(c["net_change_pct"], lambda v: f"{v:+.2f}%")
            + f"<td>{int(c['overloaded_baseline']):,} → {int(c['overloaded_avoidance']):,}</td>"
            + f"<td>{int(c['newly_overloaded']):,}</td><td>{int(c['newly_overloaded_busy']):,}</td></tr>"
        )
    table = (
        '<table class="sens"><tr><th>Case</th><th>Flights moved</th>'
        "<th>Warming contrail forcing removed</th><th>Fuel change</th>"
        "<th>Net climate change</th><th>Overloaded sector-hours, before → after</th>"
        f"<th>Newly overloaded</th><th>… in busy sectors (≥ {busy}/h)</th></tr>"
        + "".join(rows) + "</table>"
    )

    metric = [c for c in cases if c["group"] == "climate metric"]
    network = [c for c in cases if c["group"] != "climate metric"]
    if f["rerouted"] or any(c["n_rerouted"] for c in metric):
        nets = [c["net_change_J"] for c in metric]
        all_down = all(v < 0 for v in nets)
        removed = [c["warming_ef_removed_J"] for c in metric]
        share = (fmt_range(100 * min(removed) / f["warm0"], 100 * max(removed) / f["warm0"], "{:.0f}", "%")
                 if f["warm0"] else "")
        p1 = (
            f"<b>What changes with the climate metric.</b> The rule that decides whether a move is worth "
            f"its extra CO₂ changes the number of flights moved ({fmt_range(*rg['n_rerouted'])}) and the "
            f"net climate change of the sample ({fmt_range(*rg['net_change_pct'], '{:+.2f}', '%')}). Counting CO₂ "
            f"over 20 years instead of 100 makes avoidance more attractive; applying the contrail efficacy "
            f"of 0.42 (<a href=\"#ref-lee\">Lee et al., 2021</a>) cuts the weight of contrails by more than half, so fewer "
            f"moves pay off and the net gain shrinks."
        )
        p2 = (
            f"<b>What stays.</b> In every metric case avoidance removes {share} of the warming contrail "
            f"forcing. Fuel changes by {fmt_range(*rg['extra_fuel_pct'], '{:+.3f}', '%')}"
            + (", and the net climate effect of the day is a reduction." if all_down else
               ", but the net climate effect is not a reduction in every case.")
        )
    else:
        p1 = ("<b>What changes with the climate metric.</b> In this run no flight is moved under any of the "
              "four climate metrics, so the climate figures do not change.")
        p2 = "<b>What stays.</b> With no flight moved, sector load is unchanged in every case."
    new = [c["newly_overloaded"] for c in network]
    new_busy = [c["newly_overloaded_busy"] for c in network]
    if max(new, default=0) == 0:
        p3 = ("<b>What changes with the network definition.</b> No sector-hour becomes newly overloaded "
              "under any capacity rule or sector geometry tried.")
        p4 = ""
    else:
        p3 = (
            f"<b>What changes with the network definition.</b> The same moved flights give "
            f"{fmt_range(*rg['newly_overloaded_capacity'])} newly overloaded sector-hours depending on the "
            f"capacity rule, and {fmt_range(*rg['newly_overloaded_geometry'])} depending on the size of the "
            f"sectors. Counted only in busy sectors (capacity of at least {busy} entries per hour, where an "
            f"overload is not just one extra flight in a quiet cell), they are "
            f"{fmt_range(*rg['newly_overloaded_busy_network'])}."
        )
        n_pos = sum(1 for v in new if v > 0)
        p4 = (
            f"<b>Reading.</b> Moving flights adds load and creates new overloads in {n_pos} of the "
            f"{len(new)} network cases; how many is a matter of how sectors and capacities are defined, "
            f"which only real sectorisation and declared capacities can settle"
            + (f" (in busy sectors, {sum(1 for v in new_busy if v > 0)} of {len(new_busy)} cases show some)." if new_busy else ".")
        )
    paras = "".join(f"<p>{p}</p>" for p in (p1, p2, p3, p4) if p)
    return f"""{head}
<div class="prose"><p class="note">The figures above rest on choices: how CO₂ is weighed against
contrails, how capacity is set, how large sectors are. Each row below changes one choice and keeps
everything else; the main case is in bold. Climate figures use the same candidate flights and the
same contrail model results, only the decision rule changes.</p></div>
{table}
<div class="prose">{paras}</div>
{_fixed_plan_table(metric, f['rerouted'])}
"""


def how_it_works(s: dict) -> str:
    """Pedagogical section: from contrail physics to network load."""
    f = _figures(s)
    sc = s["scenario"]
    pct_forming = 100 * f["forming"] / f["n"] if f["n"] else 0.0

    rg = sens_ranges(s)
    if f["rerouted"]:
        avoid_run = (
            f"In this run, {_n(f['rerouted'])} flights ({f['share']:.1f}% of the traffic) were moved. "
            f"They removed {_pj(f['warm_removed'])} of warming contrail forcing ({f['warm_pct']:.0f}% of the "
            f"{_pj(f['warm0'])} from warming flights). Fuel burn changed by {f['dfuel_t'] * 1000:+,.1f} kg "
            f"({f['dfuel_pct']:+.3f}% of baseline fuel burn)."
        )
        if rg:
            avoid_run += (
                f" With the other climate metrics of the <a href=\"#robustness\">robustness check</a>, "
                f"{fmt_range(*rg['n_rerouted'])} flights would be moved."
            )
        net_run = (
            f"For this sample, the total climate cost (contrails + CO₂, 100-year horizon) goes from "
            f"{_pj(f['net0'])} to {_pj(f['net1'])} ({f['net_pct']:+.2f}%)"
            + (f". Across the four climate metrics the change ranges from "
               f"{fmt_range(*rg['net_change_pct'], '{:+.2f}', '%')}" if rg else "")
            + f". The change in fuel contributes {_pj(f['dco2_ef'], True)} in CO₂ terms."
        )
        network_run = (
            f"In this run the moved flights add {f['d_entries']:+,} sector entries in total, and the number "
            f"of overloaded sector-hours goes from {_n(f['ov0'])} to {_n(f['ov1'])}: {_n(f['new'])} are new and "
            f"{_n(f['resolved'])} disappeared."
        )
        if rg:
            network_run += (
                f" That count depends on how capacity and sectors are defined: "
                f"{fmt_range(*rg['newly_overloaded_network'])} newly overloaded sector-hours across the "
                f"capacity rules and sector sizes tried, {fmt_range(*rg['newly_overloaded_busy_network'])} in "
                f"busy sectors (<a href=\"#robustness\">robustness check</a>)."
            )
    else:
        avoid_run = "In this run no flight had an option that lowered its total climate cost, so none was moved."
        net_run = "The total climate cost of the day is therefore unchanged."
        network_run = "With no flight moved, sector load is unchanged in this run."

    persistent_txt = (
        f"In this run, {_n(f['forming'])} of the {_n(f['n'])} flights ({pct_forming:.0f}%) formed at least one "
        f"persistent contrail, and {_n(f['warming'])} of them had a net warming effect."
    )

    chips = "".join(
        f"<span><b>{i}</b>{t}</span>"
        for i, t in enumerate(
            ["contrails form", "some persist", "they warm or cool", "measure in joules",
             "move a few flights", "check the network"], start=1)
    )

    return f"""
<h2 id="how-it-works">How it works</h2>
<div class="prose">
<p>This section explains, step by step, the physics behind the numbers above and how the
study turns it into a question of traffic. No background in atmospheric science is assumed;
the technical details, equations and parameter values are in the <a href="#appendix-a">appendices</a>.</p>
<div class="chips">{chips}</div>

<h3><span class="n">1</span>How a contrail forms, and why only some persist</h3>
<p>A jet engine burns kerosene and releases hot, humid exhaust: every kilogram of fuel produces
about 1.23 kg of water vapour, together with soot particles. Behind the aircraft this plume mixes
with the surrounding air, which at cruise level is very cold, typically −45 °C to −65 °C. As the
plume cools, it briefly holds more water than air at its temperature can carry: water droplets
condense on the soot and freeze within a fraction of a second. That ice cloud is the contrail.</p>
<p>Whether this happens is decided by a simple thermodynamic test, the <b>Schmidt–Appleman
criterion</b>. During mixing, temperature and water vapour change in proportion, so the state of
the plume moves along a straight line on a temperature–humidity diagram. If that line crosses the
saturation curve of liquid water, a contrail forms. For today's engines and fuel this requires
ambient air colder than about −40 °C at cruise levels (lower still if the air is dry), a
condition usually met above FL300 at European latitudes, especially in winter.</p>
{_figure(svg_mixing_diagram(), "Mixing diagram drawn with the real saturation curves. The dashed lines are the paths "
         "followed by the exhaust as it dilutes; both reach liquid saturation, so both aircraft make a contrail. "
         "Only in air that is supersaturated with respect to ice (shaded) does the contrail survive.")}
<p>Forming is not persisting. Most contrails disappear within a minute because the surrounding air
is dry and the ice sublimates. A contrail lives for hours only when the air is <b>ice-supersaturated</b>:
its relative humidity over ice (RHi) is above 100 %, while it is still below saturation over
liquid water, so no natural cloud has formed. In such air the contrail ice crystals keep growing
by taking up ambient water vapour, and the contrail spreads into a sheet of cirrus that can cover
thousands of square kilometres. These <b>ice-supersaturated regions</b> (ISSRs) are typically a few
hundred metres deep and a few hundred kilometres wide. {persistent_txt}</p>

<h3><span class="n">2</span>Why a contrail warms or cools</h3>
<p>A persistent contrail acts on the Earth's energy balance in two opposite ways. By day, it
<b>reflects part of the incoming sunlight</b> back to space, which cools. Day and night, it
<b>absorbs the infrared (heat) radiation</b> emitted by the warmer surface and lower atmosphere and
re-emits less of it to space, because it is itself very cold: this traps heat and warms.</p>
{_figure(svg_radiation(), "Left: by day the cooling (reflected sunlight, yellow) and the warming (trapped infrared, "
         "purple) compete. Right: at night only the warming remains.")}
<p>Which effect wins depends on the time of day, the season, the brightness of the ground below
(a contrail over a bright cloud deck reflects little extra sunlight) and the ice crystals. On
average the warming wins. <b>Night-time contrails always warm</b>, which is why winter evenings and
nights matter most. Worldwide, the warming effect of contrail cirrus is estimated to be of the
same order as that of all the CO₂ ever emitted by aviation, with a large uncertainty
(<a href="#ref-lee">Lee et al., 2021</a>). It is also very concentrated: in Japanese airspace about
2 % of the flights caused 80 % of the contrail forcing (<a href="#ref-teoh2020">Teoh et al., 2020</a>).</p>

<h3><span class="n">3</span>Measuring the effect in joules, and comparing it with CO₂</h3>
<p>The instantaneous effect of a contrail is a <b>radiative forcing</b>: a change, in watts per
square metre, of the energy budget at the top of the atmosphere under the contrail. The contrail
grows wider and thinner over hours, then vanishes. Adding up its radiative forcing over its whole
area and its whole life gives an energy, in joules: the <b>energy forcing</b> (EF). It is the
standard per-flight measure in contrail avoidance. Positive EF means the contrail added energy to
the climate system (warming), negative means it removed energy (cooling).</p>
{_figure(svg_energy_forcing(), "Energy forcing: the radiative forcing (W/m²) of each part of the contrail, "
         "multiplied by its area (m²) and summed over its lifetime (s), gives joules.")}
<p>To decide whether moving a flight is worth it, the contrail EF must be weighed against the CO₂
of any extra fuel. CO₂ stays in the atmosphere for centuries, so its effect is converted to the
same unit over a chosen time horizon: over 100 years, emitting one kilogram of CO₂ adds about
{f['k']:.2e} J to the climate system (IPCC AR6). One kilogram of fuel produces {CO2_PER_KG_FUEL} kg of CO₂,
i.e. about {f['k'] * CO2_PER_KG_FUEL:.1e} J. {net_run}</p>

<h3><span class="n">4</span>The avoidance idea: a small change of level</h3>
<p>Because ice-supersaturated layers are thin, a flight that crosses one can usually avoid it by
flying 2,000 ft (about 600 m) higher or lower for the length of the crossing. The planner of this
study takes each flight whose contrail warms, identifies the part of its cruise that formed the
contrail, and tries four alternatives: 2,000 ft and 4,000 ft lower or higher, with realistic
climb and descent rates and within the aircraft's ceiling. Multiples of 2,000 ft keep the
semicircular rule (eastbound flights on odd levels, westbound on even). Each alternative goes
through the same contrail and fuel model as the original flight, and the flight keeps the one with
the lowest total climate cost, or its original plan if nothing is better.</p>
{_figure(svg_avoidance(), "A flight planned at FL340 crosses an ice-supersaturated layer. Descending to FL320 for "
         "the crossing avoids the persistent contrail, at the cost of a little extra fuel.")}
<p>{avoid_run} Moving a contrail can also turn it from warming to cooling (for example a daytime
contrail over a dark sea): the planner minimises the total climate cost and does not exclude these
cooling options, which is why the day's net contrail forcing (warming minus cooling contrails, here
{_pj(f['ef0'], True)} before and {_pj(f['ef1'], True)} after) can become negative after avoidance. The
report therefore quotes the warming forcing removed, which does not depend on that offset.</p>

<h3><span class="n">5</span>Why the network matters</h3>
<p>The planner in this demo optimises flights one at a time. A flight that
leaves its level does not disappear: it enters other sectors, at other levels, at the same time
as the traffic already planned there. ISSRs are large and the weather is the same for everyone, so
on a humid day many flights tend to escape the same layer in the same direction, and the layers
just above or below receive the extra load.</p>
{_figure(svg_network(), "Schematic. Each box is a sector (one area, one band of flight levels); numbers are "
         "entries per hour.")}
<p>This study therefore cuts the airspace into {_n(f['n_sectors'])} sectors (cells of {sc['cell_deg']}° by
{sc['layer_fl'] * 100:,} ft) and counts, hour by hour, how many flights enter each one, before and
after avoidance. Each sector receives a capacity derived from its own baseline load, and every
sector-hour above capacity is flagged. {network_run} This is the effect that a network manager has to
anticipate, and it is why avoidance needs to be assessed with network tools, not only flight by flight.</p>
</div>
"""


# ---------------------------------------------------------------------------
# Appendices
# ---------------------------------------------------------------------------


def _app_header(letter: str, title: str, cls: str = "") -> str:
    return f'<h2 id="appendix-{letter.lower()}"{f" class={cls!r}" if cls else ""}>Appendix {letter}. {html.escape(title)}</h2>'


def _appendix_a(s: dict) -> str:
    settings = s["run_settings"]
    humidity = (
        "The synthetic field prescribes humidity directly. No bias correction is applied."
        if settings["humidity_scaling"]["name"] == "constant_scale"
        else "This run uses histogram matching with the ERA5 model-level reference tables."
    )
    return f"""
<section class="appendix">{_app_header("A", "Contrail model")}
<div class="prose">
<p>Contrails and fuel burn are computed with the open-source library pycontrails, which implements
the Contrail Cirrus Prediction model CoCiP (<a href="#ref-schumann2012">Schumann, 2012</a>) and the
Poll–Schumann aircraft performance model (<a href="#ref-ps2021">Poll and Schumann, 2021</a>). All
flights of a run are evaluated together, in a single CoCiP call. The main steps follow.</p>

<h4>A.1 Fuel and exhaust</h4>
<p>The Poll–Schumann (PS) model gives, at each waypoint, the fuel flow and the overall propulsion
efficiency η of the aircraft from its type, mass, speed and the ambient temperature. Fuel burn per
flight is the fuel flow integrated over the one-minute segments. Kerosene properties: water vapour
emission index EI<sub>H₂O</sub> = 1.23 kg/kg, specific combustion heat Q = 43.13 MJ/kg, and
{CO2_PER_KG_FUEL} kg of CO₂ per kg of fuel.</p>

<h4>A.2 Formation: Schmidt–Appleman criterion</h4>
<p>Mixing of exhaust and ambient air follows a straight line in the (temperature T, water vapour
partial pressure e) plane, of slope</p>
<div class="eq">G = EI<sub>H₂O</sub> · c<sub>p</sub> · p / [ ε · Q · (1 − η) ]
<span class="w">c<sub>p</sub> ≈ 1004 J kg⁻¹ K⁻¹ (specific heat of air), p ambient pressure, ε = 0.622 (ratio of molar masses of water and air).</span></div>
<p>A contrail forms when this line crosses the liquid-water saturation curve. The largest ambient
temperature at which this is possible (for saturated air) is the tangent point T<sub>LM</sub>,
approximated by <a href="#ref-schumann1996">Schumann (1996)</a> as</p>
<div class="eq">T<sub>LM</sub> [°C] = −46.46 + 9.43 ln(G − 0.053) + 0.72 [ln(G − 0.053)]²
<span class="w">G in Pa/K. At 250 hPa (about FL340) with η = 0.3: G ≈ 1.64 Pa/K and T<sub>LM</sub> ≈ −42 °C. For unsaturated air the threshold T<sub>LC</sub> is lower and is solved numerically.</span></div>
<p>Waypoints that do not satisfy the criterion are dropped.</p>

<h4>A.3 Wake vortex downwash and initial persistence</h4>
<p>The wing-tip vortices carry the young contrail downwards, typically by a few tens to a few hundred
metres, within the first minutes. The maximum downward displacement Δz<sub>w</sub> is computed from the
aircraft wingspan, mass and speed and from the ambient stratification, following the
parametrisation of <a href="#ref-holzapfel">Holzäpfel (2003)</a> as used by CoCiP. The initial
contrail has width π/4 × wingspan and depth 0.5 Δz<sub>w</sub>. The descending air warms
adiabatically, so part of the ice sublimates; the surviving ice crystal number and the ice water
content are evaluated at the end of this phase. A contrail is kept as <b>initially persistent</b>
only if ice remains, which in practice requires ice-supersaturated air (RHi &gt; 100 %).</p>

<h4>A.4 Gaussian plume evolution</h4>
<p>Each contrail segment is then advected with the model wind (horizontally and vertically) in
time steps of 30 minutes. Its cross-section is a Gaussian plume described by the covariance
matrix (σ<sub>yy</sub>, σ<sub>zz</sub>, σ<sub>yz</sub>), with width √(8σ<sub>yy</sub>) and depth √(8σ<sub>zz</sub>), which grows
under turbulent diffusion (diffusivities D<sub>h</sub>, D<sub>v</sub>) and vertical wind shear s:</p>
<div class="eq">σ<sub>yy</sub>(t+Δt) = σ<sub>yy</sub> + 2(D<sub>h</sub> + s σ<sub>yz</sub>) Δt + s² σ<sub>zz</sub> Δt² + ⅔ s² D<sub>v</sub> Δt³<br>
σ<sub>zz</sub>(t+Δt) = σ<sub>zz</sub> + 2 D<sub>v</sub> Δt<br>
σ<sub>yz</sub>(t+Δt) = σ<sub>yz</sub> + s σ<sub>zz</sub> Δt + s D<sub>v</sub> Δt²
<span class="w">Then rescaled when the segment is stretched by the wind. Δt = 30 min.</span></div>
<p>Along the way, the ice water content follows the ambient humidity (growth in supersaturated air,
sublimation in subsaturated air), ice crystals are lost by aggregation, turbulent mixing and
sedimentation, and the optical depth τ follows from the ice content and the crystal radius. The
segment ends when its optical depth falls below 10⁻⁶, its ice number density leaves a plausible
range, it leaves the weather domain, or it reaches the maximum age.</p>

<h4>A.5 Radiative forcing</h4>
<p>At each step the local radiative forcing (W/m², at the top of the atmosphere, relative to the same
scene without the contrail) is computed with the parametric model of
<a href="#ref-schumann2012rf">Schumann et al. (2012)</a>, fitted to detailed radiative transfer
calculations:</p>
<div class="eq">RF<sub>LW</sub> = [ OLR − k<sub>T</sub>(T − T₀) ] · [ 1 − exp(−δ<sub>τ</sub> F<sub>LW</sub>(r<sub>eff</sub>) τ) ] · E<sub>LW</sub>(τ<sub>cirrus</sub>) ≥ 0<br>
RF<sub>SW</sub> = − SDR · (t<sub>A</sub> − A<sub>eff</sub>)² · α<sub>c</sub>(τ, μ, r<sub>eff</sub>) · E<sub>SW</sub>(τ<sub>cirrus</sub>, μ) ≤ 0<br>
RF′ = RF<sub>LW</sub> + RF<sub>SW</sub>
<span class="w">OLR outgoing longwave radiation and SDR incoming solar radiation (from ERA5 top-of-atmosphere fluxes), T contrail temperature, A<sub>eff</sub> albedo of the scene below, μ cosine of the solar zenith angle, τ contrail optical depth, τ<sub>cirrus</sub> optical depth of natural cirrus above, r<sub>eff</sub> effective ice crystal radius; the other symbols are fitted constants, given per ice crystal habit and weighted by habit.</span></div>
<p>At night SDR = 0, so RF′ = RF<sub>LW</sub> ≥ 0: night-time contrails always warm in this model.</p>

<h4>A.6 Energy forcing</h4>
<div class="eq">EF = ∫<sub>life</sub> ∫<sub>area</sub> RF′ dA dt ≈ Σ<sub>steps</sub> RF′ · W · L · Δt
<span class="w">W contrail width, L segment length, Δt time step; in joules. The EF is attributed to the waypoint that formed the segment.</span></div>
<p>The per-flight EF used everywhere in this report is the sum of the EF of all its segments. As
an order of magnitude, a single persistent contrail reaches 10¹² to 10¹⁴ J.</p>

<h4>A.7 Humidity correction</h4>
<p><b>{humidity}</b></p>
<p>ERA5, like other weather models, underestimates ice supersaturation at cruise levels: its
relative humidity over ice clusters just below 100 % and rarely reaches the values measured in
flight. Without correction CoCiP would predict too few persistent contrails. Following the
IAGOS-calibrated approach of <a href="#ref-teoh2022">Teoh et al. (2022)</a> (refined globally by
<a href="#ref-teoh2024">Teoh et al., 2024</a>), the ERA5 RHi is corrected so that its statistical
distribution matches that measured by instruments on board IAGOS airliners. ERA5 runs use the
pycontrails <i>histogram matching</i> variant: each ERA5 RHi value is replaced by the IAGOS value of
the same quantile, using the reference tables for ERA5 model-level data. Teoh et al. (2022) used a
two-coefficient parametric form of the same idea.</p>

<h4>A.8 Maximum age and weather window</h4>
<p>This run follows contrails for up to {settings['max_age_hours']} hours.
The meteorological grid spans {settings['met_start_utc']} to {settings['met_end_utc']} UTC.
Time and domain limits can truncate the forcing of long-lived contrails in both scenarios.</p>
</div></section>
"""


def _appendix_b(s: dict) -> str:
    f = _figures(s)
    k100 = AGWP100_CO2_W_M2_YR_PER_KG * EARTH_SURFACE_M2 * SECONDS_PER_YEAR
    k20 = AGWP20_CO2_W_M2_YR_PER_KG * EARTH_SURFACE_M2 * SECONDS_PER_YEAR
    co2_20 = f["co2_ef0"] * k20 / f["k"] if f["k"] else 0.0
    return f"""
<section class="appendix">{_app_header("B", "Climate metric", "y")}
<div class="prose">
<p>Contrail EF is an energy delivered within hours; CO₂ keeps forcing the climate for centuries.
To compare them, the CO₂ emitted is converted to an equivalent energy forcing with its
<b>absolute global warming potential</b> (AGWP): the radiative forcing of 1 kg of CO₂ integrated
over a time horizon H, in W m⁻² yr kg⁻¹. Multiplying by the Earth's surface and the number of
seconds in a year gives joules per kilogram:</p>
<div class="eq">EF<sub>CO₂</sub> per kg = AGWP<sub>H</sub> × A<sub>Earth</sub> × s<sub>yr</sub>
 = {AGWP100_CO2_W_M2_YR_PER_KG * 1e12:.4f} × 10⁻¹² × 5.101 × 10¹⁴ m² × 3.156 × 10⁷ s ≈ {k100:.3e} J/kg CO₂
<span class="w">AGWP₁₀₀ of CO₂ = {AGWP100_CO2_W_M2_YR_PER_KG * 1e12:.4f} pW m⁻² yr kg⁻¹
(<a href="#ref-ipcc">IPCC AR6 WGI, corrected Table 7.SM.7</a>).
With {CO2_PER_KG_FUEL} kg CO₂ per kg of fuel this gives ≈ {k100 * CO2_PER_KG_FUEL:.2e} J per kg of fuel.</span></div>
<p>The climate cost of a flight, used by the planner, is then</p>
<div class="eq">C = EF<sub>contrail</sub> + {CO2_PER_KG_FUEL} × m<sub>fuel</sub> × EF<sub>CO₂</sub> per kg</div>
<p><a href="#ref-borella">Borella et al. (2024)</a> show that converting contrail EF this way is
consistent with an AGWP-based comparison for horizons longer than about a year, so this is a
GWP₁₀₀-style comparison. In this run the CO₂ of the day's {f['fuel0_t']:,.0f} t of fuel is worth
{_pj(f['co2_ef0'])}, against {_pj(f['ef0'], True)} for the baseline contrails.</p>

<h4>Sensitivity to the time horizon</h4>
<p>The choice of H is a value judgement, not a physical constant. Over 20 years
(AGWP₂₀ = {AGWP20_CO2_W_M2_YR_PER_KG * 1e12:.4f} pW m⁻² yr kg⁻¹, same table), 1 kg of CO₂ is worth {k20:.2e} J, about
{k100 / k20:.1f} times less. The CO₂ of the day would then weigh {_pj(co2_20)} instead of
{_pj(f['co2_ef0'])}. With less weight on fuel, a smaller reduction in contrail
forcing can justify the same fuel penalty.</p>

<h4>Efficacy</h4>
<p>One watt per square metre of contrail forcing warms the surface less than one watt of CO₂
forcing. <a href="#ref-lee">Lee et al. (2021)</a> use a ratio of effective to plain radiative
forcing of {CONTRAIL_ERF_RF_RATIO} for contrail cirrus. No efficacy is applied in the main case; applying it
scales the contrail term (baseline {_pj(f['ef0'], True)} → {_pj(CONTRAIL_ERF_RF_RATIO * f['ef0'], True)}) and
reduces the number of flights worth moving. The <a href="#robustness">robustness check</a> reruns the
decision with AGWP₂₀, with the efficacy, and with both together, reusing the same
contrail model results. Together with the factor-of-two uncertainty on contrail EF
itself, this is why the metric is a parameter of the planner (<code>co2_ef_J_per_kg_co2</code> and <code>efficacy</code>),
not a hard-coded truth.</p>
</div></section>
"""


def _appendix_c(s: dict) -> str:
    sc = s["scenario"]
    offsets = ", ".join(f"{o:+,}" for o in sc["offsets_ft"])
    ceilings = ", ".join(f"{t} FL{fl}" for t, fl in MAX_FL_BY_TYPE.items())
    return f"""
<section class="appendix">{_app_header("C", "Avoidance algorithm")}
<div class="prose">
<ol>
<li><b>Candidates.</b> Flights whose baseline contrail EF is positive.</li>
<li><b>Window.</b> The level part of the cruise is the set of waypoints within 50 ft of the flight's
highest altitude. The avoidance window runs from the first to the last cruise waypoint with
EF &gt; 0, widened by 5 minutes on each side and clipped to the cruise.</li>
<li><b>Options.</b> Offsets of {offsets} ft. The new altitude profile is a trapezoid: it reaches the
new level at the start of the window and leaves it at the end, with ramps at 1,000 ft/min when
climbing and 1,500 ft/min when descending. Ramps must fit inside the cruise; the window shrinks if
needed and the option is dropped if nothing is left. Options above the type's certified ceiling
({ceilings}; FL410 for other types) or below FL250 are dropped.</li>
<li><b>Batch evaluation.</b> For each offset, all candidates that can use it are shifted together
and evaluated in one CoCiP run. The model assumes independent flights.</li>
<li><b>Decision.</b> Each flight keeps the option with the lowest climate cost C
(<a href="#appendix-b">appendix B</a>), or its original profile if no option beats it.</li>
</ol>
<pre class="code">for flight in flights:
    if EF_contrail(flight) &lt;= 0: continue                # not a candidate
    window = cruise waypoints with EF &gt; 0, ± 5 min, inside cruise
    for offset in {offsets}:
        if not (FL250 &lt;= cruise + offset &lt;= ceiling(type)): continue
        profile[offset] = trapezoid(window, offset, climb=1000, descent=1500)
for offset in offsets:                                   # one batch per feasible offset
    result[offset] = CoCiP + PS(all profiles with this offset)
for flight in candidates:
    best = argmin over {{baseline}} ∪ options of  EF_contrail + 3.16 · fuel · EF_CO2/kg
    apply best profile</pre>
<p>Lateral position and the timestamps of every waypoint are kept: only altitude changes. Over a
window of tens of minutes, the speed change with altitude would shift timings by well under a
minute. No air traffic control constraint and no interaction between flights is applied at this
stage: measuring their consequence on sectors is the purpose of the next step.</p>
</div></section>
"""


def _appendix_d(s: dict) -> str:
    from .traffic import (
        AIRPORTS,
        CLIMB_RATE_FT_MIN,
        CRUISE_TAS_KT,
        DESCENT_RATE_FT_MIN,
        MIN_PAIR_DISTANCE_KM,
        NARROWBODY_MIX,
        WIDEBODY_MIX,
    )

    sc = s["scenario"]
    narrow = ", ".join(f"{t} {100 * p:.0f}%" for t, p in NARROWBODY_MIX.items())
    wide = ", ".join(f"{t} {100 * p:.0f}%" for t, p in WIDEBODY_MIX.items())
    tas = f"{min(CRUISE_TAS_KT.values())}–{max(CRUISE_TAS_KT.values())} kt"
    return f"""
<section class="appendix">{_app_header("D", "Traffic model", "p")}
<div class="prose">
<p>The traffic is synthetic, built to have realistic volumes, geography, timing and fleet, and to be
fully reproducible (seed {sc['seed']}).</p>
<ul>
<li><b>Airports.</b> {len(AIRPORTS)} major European airports, each with a size weight (for example
10 for Paris-CDG and London-Heathrow, 1.5 for Luxembourg).</li>
<li><b>City pairs.</b> Every ordered pair at least {MIN_PAIR_DISTANCE_KM:.0f} km apart whose great
circle crosses the study area ({sc['lon_min']}° to {sc['lon_max']}° E, {sc['lat_min']}° to
{sc['lat_max']}° N). Pairs are drawn with a gravity-model weight
<span style="white-space:nowrap">w<sub>ij</sub> = s<sub>i</sub> s<sub>j</sub> exp(−d<sub>ij</sub> / 2000 km)</span>.</li>
<li><b>Departure times.</b> An hourly demand profile, quiet at night and peaking in the morning and
early evening, uniform within each hour.</li>
<li><b>Aircraft.</b> Narrowbody mix: {narrow}. Widebodies ({wide}) replace narrowbodies with a
probability rising from 0 at 1,500 km to 30 % beyond 2,500 km. Cruise true airspeed {tas} by type,
±3 % per flight.</li>
<li><b>Vertical profile.</b> Climb at {CLIMB_RATE_FT_MIN:,.0f} ft/min (mean ground speed 60 % of cruise
speed), level cruise, descent at {DESCENT_RATE_FT_MIN:,.0f} ft/min (65 %). Cruise level drawn between
FL330 and FL390, capped so that climb and descent fit in 80 % of the route.</li>
<li><b>Semicircular rule.</b> Flights with an initial true track between 0° and 180° (eastbound) fly
odd thousands of feet (FL330, 350, 370, 390), the others even thousands (FL340, 360, 380).</li>
<li><b>Lateral path and sampling.</b> Great circle between the airports, one waypoint per minute
({_n(s.get('n_waypoints', 0))} waypoints in this run). No wind: ground speed equals airspeed.</li>
</ul>
</div></section>
"""


def _appendix_e(s: dict) -> str:
    sc = s["scenario"]
    sec = s["sectors"]
    t = s.get("timings_s", {}).get("sectors")
    n_layers = math.ceil((sc["fl_max"] - sc["fl_min"]) / sc["layer_fl"] - 1e-9)
    layers = ", ".join(
        f"FL{sc['fl_min'] + i * sc['layer_fl']}–{min(sc['fl_min'] + (i + 1) * sc['layer_fl'], sc['fl_max'])}"
        for i in range(n_layers)
    )
    timing = f" The whole sector step of this run (both scenarios, capacities, comparison) took {t * 1000:.0f} ms." if t else ""
    return f"""
<section class="appendix">{_app_header("E", "Sector load")}
<div class="prose">
<h4>Sectors</h4>
<p>The study volume ({sc['lon_min']}° to {sc['lon_max']}° E, {sc['lat_min']}° to {sc['lat_max']}° N,
FL{sc['fl_min']} to FL{sc['fl_max']}) is cut into cells of {sc['cell_deg']}° × {sc['cell_deg']}° and layers of
{sc['layer_fl']} flight levels ({layers}): {_n(sec['n_sectors'])} sectors. Their identifier is</p>
<div class="eq">id = (layer × n<sub>lat</sub> + i<sub>lat</sub>) × n<sub>lon</sub> + i<sub>lon</sub>,
 &nbsp; i = ⌊(x − x<sub>min</sub>) / cell⌋
<span class="w">Bounds are inclusive at the bottom and exclusive at the top.
A position at FL{sc['fl_max']} or above gets −1 and is outside the count.</span></div>
<p>Cruise levels FL330 to FL390 fall in the two upper layers, so a 2,000 ft or 4,000 ft change
often moves a flight to another layer, hence another sector.</p>

<h4>Load</h4>
<ul>
<li><b>Entries</b> of a sector in an hour: the number of waypoints in the sector, during that hour,
whose previous waypoint (same flight) was in another sector or outside; the first waypoint of a
flight counts as an entry if it is inside. This is the usual "entry count" of capacity planning.</li>
<li><b>Occupancy</b> counts flight-minutes in the sector of the first waypoint of each segment.
Intervals crossing an hour boundary are split between hours without adding entries.</li>
</ul>
<p>In-grid occupancy changes from {sec['total_occupancy_min_baseline']:,.1f} to
{sec['total_occupancy_min_scenario']:,.1f} flight-minutes
({sec['total_occupancy_min_delta']:+,.1f}). Flight times are fixed, so a change in this total
reflects time shifted across the vertical limits of the grid. It does not represent
time saved or lost in flight.</p>

<h4>Capacity and overload</h4>
<div class="eq">capacity = max(1, ⌈ P{sc['capacity_percentile']:g}(baseline hourly entries of the sector) × {sc['capacity_factor']:g} ⌉)
<span class="w">The percentile runs over the hours in which the sector has traffic. A sector-hour is overloaded when entries &gt; capacity. A sector with no baseline traffic gets a capacity of 1.</span></div>
<p>The multiplier and rounding mean the percentile alone does not determine the share of overloads.
These capacities are illustrative. The
comparison reports, for every sector-hour, baseline and avoidance entries, and counts the
<b>newly overloaded</b> sector-hours (over capacity with avoidance, not in the baseline) and the
<b>resolved</b> ones (the reverse).</p>

<h4>C++ kernel</h4>
<p>Counting is the hot loop of a network study, so it is written in C++17 and exposed to Python
with pybind11. The kernel takes three flat arrays sorted by flight then time (flight index, sector
id, time in minutes), visits each waypoint and crossed time boundary, accumulates entries and occupancy in a hash map keyed
by (sector, hour), releases the Python interpreter lock during the loop, and returns arrays sorted
by (sector, hour). A NumPy implementation with exactly the same rules is kept as a fallback and as
the reference: the tests require identical results on 120,000 random waypoints, for one-hour and
15-minute bins.{timing}</p>
</div></section>
"""


def _appendix_f(s: dict) -> str:
    fields = [
        ("1", "segment identifier", "first and last point names"),
        ("2–3", "origin, destination", "ICAO codes"),
        ("4", "aircraft type", "ICAO designator"),
        ("5–6", "begin, end time", "HHMMSS"),
        ("7–8", "begin, end flight level", "hundreds of feet"),
        ("9", "status", "0 climb, 1 descent, 2 cruise"),
        ("10", "callsign", ""),
        ("11–12", "begin, end date", "YYMMDD"),
        ("13–16", "begin and end latitude, longitude", "decimal minutes of arc"),
        ("17", "flight identifier", "integer, unique per flight"),
        ("18", "sequence", "1, 2, … within the flight"),
        ("19", "segment length", "nautical miles"),
        ("20", "parity", "0 here"),
    ]
    rows = "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in fields)
    return f"""
<section class="appendix">{_app_header("F", "Data and outputs", "y")}
<div class="prose">
<h4>Weather for ERA5 runs</h4>
<p>ERA5 is the fifth-generation global reanalysis of ECMWF (<a href="#ref-hersbach">Hersbach et al.,
2020</a>): hourly, 0.25° (about 28 km) horizontal resolution, produced by assimilating observations
into a weather model. It is read directly from the public, analysis-ready ARCO-ERA5 copy on Google
Cloud Storage (no account needed). Used: temperature, specific humidity, wind components, vertical
velocity and cloud ice water content on the 9 pressure levels from 150 to 450 hPa (about FL210 to
FL450), plus the top-of-atmosphere net solar and thermal radiation. Data are cropped to the traffic
area plus a 5° margin, from one hour before the first departure to the last arrival plus the contrail age limit, and cached
locally one hour at a time.</p>

<h4>Outputs of a run</h4>
<ul>
<li><code>report.html</code> contains this report. Interactive figures require network access.</li>
<li><code>summary.json</code> includes key figures, timings, model settings, library versions and sensitivity ranges.</li>
<li><code>sensitivity.csv</code> reports the metric, capacity and geometry cases. Metric rows
include changes in joules for the re-optimised and fixed plans, and the number of moves
that increase individual climate cost under the new weights.</li>
<li><code>decisions.csv</code>: one row per candidate flight: chosen offset, window, EF and fuel before
and after, climate cost before and after.</li>
<li><code>sector_comparison.csv</code> lists entries, occupancy in flight-minutes, capacity
and overload flags for each active sector-hour.</li>
<li><code>baseline.so6</code>, <code>avoidance.so6</code>: both traffic samples in the SO6 segment format.</li>
</ul>

<h4>SO6 format</h4>
<p>SO6 is the flat text format of trajectory segments read by network simulation tools: one line per
segment between two consecutive points, 20 blank-separated fields. Trajectories are thinned to one
point per minute while keeping every change of vertical phase, so level changes stay exact. The
export rounds to whole seconds and flight levels. Points in a common rounded second are merged.</p>
<table class="plain"><tr><th>Field</th><th>Content</th><th>Format</th></tr>{rows}</table>
<p class="note">Conventions not fixed by public sources (sign of west longitudes, synthetic point
names, the climb/descent threshold) are documented in <code>so6.py</code>.</p>
</div></section>
"""


def _appendix_g(s: dict) -> str:
    return f"""
<section class="appendix">{_app_header("G", "Validation and tests", "p")}
<div class="prose">
<p>Every module has its own tests. The default suite (more than 60 tests) runs offline in seconds;
one extra test, run on demand, downloads a small piece of real ERA5.</p>
<table class="plain"><tr><th>Area</th><th>What is checked</th></tr>
<tr><td>Traffic</td><td>Same seed gives the same traffic; schema and sorting; strictly increasing time;
altitudes within limits and a climb–cruise–descent profile; semicircular rule; plausible flight
durations; every flight crosses the study area.</td></tr>
<tr><td>Weather</td><td>The synthetic atmosphere has every variable CoCiP needs and its ice-supersaturated
region is where intended; CoCiP runs on it; real ERA5 download of a small box (on demand).</td></tr>
<tr><td>Contrails</td><td>Results aligned with the input waypoints; a night flight through the
supersaturated region forms a warming contrail, a flight below it forms none; a daytime contrail
cools; fuel of a one-hour A320 flight is plausible; flights across midnight and outside the weather
domain are handled.</td></tr>
<tr><td>Avoidance</td><td>With a stub contrail model: the best offset is chosen and aircraft ceilings and
the FL250 floor are respected; the original plan is kept when nothing helps or the contrail is
negligible; other flights are untouched; transitions respect the vertical rates and the window; the
model is called once per offset; summary figures add up; the CO₂ constant equals
{CO2_EF_J_PER_KG_CO2:.3e} J/kg; offsets that break the semicircular rule raise a warning.</td></tr>
<tr><td>Sectors</td><td>Hand-built trajectories with known answers (enter, exit and re-enter; several
flights; crossing an hour boundary; vertical limits; empty and unsorted input); C++ equals NumPy on
random traffic; capacities; overload, newly overloaded and resolved sector-hours.</td></tr>
<tr><td>Sensitivity</td><td>With a stub contrail model: the main metric case reproduces the main
decision; the cached option results are reused without calling the model again; AGWP₂₀ moves at least
as many flights and the efficacy at most as many; the warming forcing removed adds up; capacity rules
are ordered as expected; the floor rule leaves no capacity below 10; every geometry is counted.</td></tr>
<tr><td>SO6</td><td>Round trip across midnight; field formats; segment counts; thinning keeps the
end points and level changes.</td></tr>
<tr><td>Pipeline and report</td><td>End-to-end run on synthetic weather in seconds; at least one flight
moved; all output files written; summary keys; report key figures, sections and appendix anchors present,
including when no flight is moved.</td></tr>
</table>
</div></section>
"""


def _appendix_h(s: dict) -> str:
    return f"""
<section class="appendix">{_app_header("H", "Limits and next steps")}
<div class="prose">
<p>This is a demonstrator: one day, one area, synthetic traffic and simplified sectors. Its figures
are illustrative; the method is the point.</p>
<h4>What a real network study would add</h4>
<p>The sector part of this demo uses a regular grid and capacities derived from the baseline itself,
so it shows where load grows, not where a control room would actually say no; the robustness check
shows that the number of new overloads moves with those choices. A real study would replay the same
two traffic samples on the <b>real sectorisation</b> (the sector configurations opened hour by hour)
with <b>declared capacities</b>; use <b>real flight plans</b> flown with the wind of the day instead of
great circles in still air; model the <b>flow-management response</b> (delays, level capping,
refused or traded avoidance requests) rather than counting overloads; and cover <b>several days and
seasons</b>, since one winter day says little about how often the network effect bites.</p>
<p>The natural next steps are:</p>
<ul>
<li><b>A real network model.</b> Replay the two SO6 traffic samples in a network simulation tool
with real flight plans, the real sectorisation and sector configurations of the day, and declared
capacities, instead of a regular grid with capacities derived from the baseline.</li>
<li><b>Flow management response.</b> Model what the network would do with the new overloads: delays,
level capping, rerouting, or refusing some avoidance requests. Avoidance and capacity would then be
optimised together, for example by giving priority to the flights with the largest climate benefit
per unit of added load.</li>
<li><b>Richer manoeuvres.</b> Lateral reroutes and combined lateral–vertical options, step climbs,
speed changes, and the corresponding changes in timing.</li>
<li><b>Uncertainty.</b> Contrail EF is uncertain by about a factor of two. The
<a href="#robustness">robustness check</a> already varies the climate metric (horizon, efficacy), the
capacity rule and the sector size; ensemble weather (the ten ERA5 ensemble members) and CoCiP
parameter uncertainty should be propagated too, to give ranges and probabilities, and decisions made
only where the benefit is robust.</li>
<li><b>Forecast instead of reanalysis.</b> Operational use needs forecast weather and a check, after the
fact, against satellite contrail observations.</li>
<li><b>Scale.</b> More days and seasons, the full European area and traffic, to see how often the
network effect matters.</li>
</ul>
</div></section>
"""


_REFERENCES = [
    ("schumann1996", "Schumann, U. (1996). On conditions for contrail formation from aircraft exhausts. "
     "<i>Meteorologische Zeitschrift</i> 5, 4–23."),
    ("holzapfel", "Holzäpfel, F. (2003). Probabilistic two-phase wake vortex decay and transport model. "
     "<i>Journal of Aircraft</i> 40(2), 323–331."),
    ("schumann2012", "Schumann, U. (2012). A contrail cirrus prediction model. <i>Geoscientific Model "
     "Development</i> 5, 543–580. doi:10.5194/gmd-5-543-2012"),
    ("schumann2012rf", "Schumann, U., Mayer, B., Graf, K., Mannstein, H. (2012). A parametric radiative "
     "forcing model for contrail cirrus. <i>Journal of Applied Meteorology and Climatology</i> 51, "
     "1391–1406. doi:10.1175/JAMC-D-11-0242.1"),
    ("teoh2020", "Teoh, R. et al. (2020). Mitigating the climate forcing of aircraft contrails by "
     "small-scale diversions and technology adoption. <i>Environmental Science &amp; Technology</i> 54, "
     "2941–2950."),
    ("ps2021", "Poll, D. I. A., Schumann, U. (2021). An estimation method for the fuel burn and other "
     "performance characteristics of civil transport aircraft in the cruise. Part 1: fundamental "
     "quantities and governing relations for a general atmosphere. <i>The Aeronautical Journal</i> "
     "125(1284), 257–295. doi:10.1017/aer.2020.62"),
    ("lee", "Lee, D. S. et al. (2021). The contribution of global aviation to anthropogenic climate "
     "forcing for 2000 to 2018. <i>Atmospheric Environment</i> 244, 117834."),
    ("ipcc", "IPCC (2021). Climate Change 2021: The Physical Science Basis. Working Group I contribution "
     "to the Sixth Assessment Report, Chapter 7 (Forster et al.) and supplementary material, "
     'Table 7.SM.7, corrected in the <a href="https://www.ipcc.ch/report/ar6/wg1/downloads/report/'
     'IPCC_AR6_WGI_Errata.pdf#page=5">7 October 2025 errata, p. 5</a>.'),
    ("hersbach", "Hersbach, H. et al. (2020). The ERA5 global reanalysis. <i>Quarterly Journal of the "
     "Royal Meteorological Society</i> 146, 1999–2049. doi:10.1002/qj.3803"),
    ("teoh2022", "Teoh, R. et al. (2022). Aviation contrail climate effects in the North Atlantic from "
     "2016 to 2021. <i>Atmospheric Chemistry and Physics</i> 22, 10919–10935. "
     "doi:10.5194/acp-22-10919-2022"),
    ("teoh2024", "Teoh, R. et al. (2024). Global aviation contrail climate effects from 2019 to 2021. "
     "<i>Atmospheric Chemistry and Physics</i> 24, 6071–6093. doi:10.5194/acp-24-6071-2024"),
    ("borella", "Borella, A. et al. (2024). The importance of an informed choice of CO₂-equivalence "
     "metrics for contrail avoidance. <i>Atmospheric Chemistry and Physics</i> 24, 9401–9417."),
    ("smretschnig", "Smretschnig, J. et al. (2026). Can we achieve significant climate mitigation by "
     "optimising only for contrails? JECATS preprint jecats-2026-13."),
    ("pycontrails", "pycontrails: Python library for modelling aviation climate impacts. "
     "https://py.contrails.org"),
]


def _appendix_i(s: dict) -> str:
    items = "".join(f'<li id="ref-{k}">{v}</li>' for k, v in _REFERENCES)
    return f"""
<section class="appendix">{_app_header("I", "References", "y")}
<div class="prose"><ol class="refs">{items}</ol></div></section>
"""


def appendices(s: dict) -> str:
    """All appendices, A to I, as one HTML fragment."""
    parts = [_appendix_a, _appendix_b, _appendix_c, _appendix_d, _appendix_e, _appendix_f,
             _appendix_g, _appendix_h, _appendix_i]
    return '<div class="appendix-title" id="appendices">Appendices</div>' + "".join(p(s) for p in parts)
