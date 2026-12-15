"""HTML report of one pipeline run with interactive Plotly charts."""

from __future__ import annotations

import html
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from . import report_text
from .pipeline import RunResult

#: Colour per chosen offset (feet): diverging set from the Improba palette.
OFFSET_COLOURS = {-4000: "#203D52", -2000: "#3ECFD9", 2000: "#FFCC49", 4000: "#B077DD"}
_NAVY, _NAVY_SOFT = "#203D52", "#2B4C66"
_CYAN, _YELLOW, _PURPLE = "#3ECFD9", "#FFCC49", "#B077DD"
_MUTED, _SOFT, _GRID, _PANEL = "#5A7386", "#8FA3B5", "#E3EAF0", "#F4F7F9"
_BASE = _NAVY
_AVOID = _CYAN
_ALERT = _PURPLE
_FONT = "Varela Round, system-ui, sans-serif"
_FONT_URL = "https://fonts.googleapis.com/css2?family=Varela+Round&display=swap"
_REPO_URL = "https://github.com/Improba/atm-contrail-demo"

CSS = """
:root{--ink:#203D52;--muted:#5A7386;--soft:#8FA3B5;--line:#E3EAF0;--panel:#F4F7F9;
 --cyan:#3ECFD9;--yellow:#FFCC49;--purple:#B077DD;
 --grad:linear-gradient(90deg,#3ECFD9,#FFCC49,#B077DD)}
*{box-sizing:border-box}
body{margin:0;background:#fff;color:var(--ink);line-height:1.6;
 font-family:"Varela Round",system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;font-weight:400}
header.top{max-width:1080px;margin:0 auto;padding:32px 20px 0}
header.top .logo{height:36px;display:block;margin-bottom:28px}
header.top .logo svg{height:36px;width:auto;display:block}
.bar{height:4px;background:var(--grad);border-radius:2px}
main{max-width:1080px;margin:0 auto;padding:8px 20px 48px}
h1{font-size:2rem;line-height:1.2;margin:0 0 10px;color:var(--ink);font-weight:400}
h2{font-size:1.25rem;font-weight:400;margin:56px 0 14px;padding-left:12px;color:var(--ink);
 border-left:4px solid var(--cyan)}
h2.y{border-left-color:var(--yellow)}h2.p{border-left-color:var(--purple)}
p.lead{font-size:1.05rem;color:var(--muted);max-width:760px;margin:0 0 8px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:16px;margin:28px 0}
.tile{background:var(--panel);border-radius:12px;padding:16px 18px;border-top:4px solid var(--cyan)}
.tile.a-y{border-top-color:var(--yellow)}.tile.a-p{border-top-color:var(--purple)}
.tile .v{font-size:1.6rem;color:var(--ink);font-variant-numeric:tabular-nums;line-height:1.3}
.tile .l{font-size:.85rem;color:var(--muted);margin-top:2px}
.tile .s{font-size:.8rem;color:var(--soft);margin-top:4px}
table{border-collapse:collapse;width:100%;font-size:.9rem;background:#fff}
th,td{padding:10px 12px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th:nth-child(2),td:nth-child(2),th:nth-child(3),td:nth-child(3){text-align:left}
th{color:var(--muted);font-weight:400;background:var(--panel);border-bottom:2px solid var(--line);font-size:.82rem}
tr:nth-child(even) td{background:#FAFBFC}
.note{color:var(--muted);font-size:.9rem}
.empty{padding:22px;background:var(--panel);border-radius:12px;color:var(--muted)}
ul{padding-left:20px}li{margin-bottom:8px}
.method{background:var(--panel);border-radius:12px;padding:8px 28px 18px;margin-top:8px}
.method b{color:var(--ink)}
footer{max-width:1080px;margin:0 auto;padding:0 20px 40px;color:var(--muted);font-size:.85rem}
footer .bar{margin-bottom:20px}
footer a{color:var(--ink);text-decoration:none;border-bottom:2px solid var(--cyan)}
footer a:hover{border-bottom-color:var(--purple)}
footer .meta{color:var(--soft);margin-top:6px;font-size:.8rem}
"""


def _logo_svg() -> str:
    """Inline the Improba logo (light-background variant), sized by CSS."""
    from importlib.resources import files

    svg = (files("atm_contrail_demo") / "assets" / "improba_logo.svg").read_text(encoding="utf-8")
    svg = re.sub(r"<svg\b[^>]*>", lambda m: re.sub(r'\s(width|height)="[^"]*"', "", m.group(0)).replace(
        "<svg", '<svg role="img" aria-label="Improba"', 1), svg, count=1)
    return svg


def _style_fig(fig: go.Figure) -> None:
    """Apply the brand font, colours and light grid to a figure."""
    fig.update_layout(
        font={"family": _FONT, "color": _NAVY, "size": 13},
        colorway=[_CYAN, _PURPLE, _YELLOW, _NAVY, _NAVY_SOFT],
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="#FFFFFF",
        hoverlabel={"font": {"family": _FONT}},
    )
    fig.update_xaxes(gridcolor=_GRID, linecolor=_GRID, zerolinecolor=_GRID)
    fig.update_yaxes(gridcolor=_GRID, linecolor=_GRID, zerolinecolor=_GRID)


def _tile(tid: str, label: str, value: str, sub: str = "", accent: str = "") -> str:
    sub_html = f'<div class="s">{html.escape(sub)}</div>' if sub else ""
    return (
        f'<div class="tile{" a-" + accent if accent else ""}" id="{tid}"><div class="v">{html.escape(value)}</div>'
        f'<div class="l">{html.escape(label)}</div>{sub_html}</div>'
    )


def _fmt_int(x) -> str:
    return f"{int(x):,}"


def _fmt_energy(joules: float) -> str:
    """Energy in J with a readable prefix, sign kept."""
    for unit, scale in (("PJ", 1e15), ("TJ", 1e12), ("GJ", 1e9), ("MJ", 1e6)):
        if abs(joules) >= scale:
            return f"{joules / scale:+.2f} {unit}"
    return f"{joules:+.0f} J"


def _empty(msg: str) -> str:
    return f'<div class="empty">{html.escape(msg)}</div>'


def _fig_html(fig: go.Figure, first: bool) -> str:
    return fig.to_html(
        full_html=False,
        include_plotlyjs="cdn" if first else False,
        config={"displaylogo": False},
    )


def _fmt_energy_abs(joules: float) -> str:
    return _fmt_energy(abs(joules)).lstrip("+-")


def _tiles(r: RunResult) -> str:
    s = r.summary
    a = s["avoidance"]
    sec = s["sectors"]
    rg = report_text.sens_ranges(s)
    fr = report_text.fmt_range
    net = a["net_change_J"]
    net_pct = a.get("net_change_pct", 100 * net / a["net_before_J"] if a["net_before_J"] else 0.0)
    warm0 = a.get("warming_ef_before_J", 0.0)
    warm_removed = a.get("warming_ef_removed_J", 0.0)
    warm_pct = 100 * warm_removed / warm0 if warm0 else 0.0
    rerouted_sub = f'{100 * a["share_rerouted"]:.1f}% of all flights'
    fuel_sub = f'{a["extra_fuel_kg"]:+,.0f} kg'
    if rg:
        net_tile = ("kpi-net", "net climate change, contrails + CO2, across climate metrics",
                    fr(*rg["net_change_pct"], "{:+.2f}", "%"),
                    f"main case (100-year CO2, no efficacy): {net_pct:+.2f}%, {_fmt_energy(net)}")
        new_tile = ("kpi-newly-overloaded", "newly overloaded sector-hours, across capacity rules",
                    fr(*rg["newly_overloaded_capacity"]),
                    f'main case {sec["newly_overloaded"]:,} ({sec["resolved_overloaded"]:,} resolved); '
                    f'{fr(*rg["newly_overloaded_busy_network"])} in busy sectors')
        rerouted_sub += f'; {fr(*rg["n_rerouted"])} across climate metrics'
        fuel_sub += f'; {fr(*rg["extra_fuel_pct"], "{:+.3f}", "%")} across climate metrics'
    else:
        net_word = "net cooling" if net < 0 else ("net warming" if net > 0 else "no change")
        net_tile = ("kpi-net", "net climate change", f"{net_pct:+.0f}%",
                    f"{_fmt_energy(net)}, {net_word} (contrails + CO2)")
        new_tile = ("kpi-newly-overloaded", "newly overloaded sector-hours",
                    _fmt_int(sec["newly_overloaded"]), f'{sec["resolved_overloaded"]:,} resolved')
    tiles = [
        _tile("kpi-flights", "flights simulated", _fmt_int(s["n_flights"])),
        _tile(
            "kpi-warming",
            "flights forming warming contrails",
            _fmt_int(s["contrails"]["n_flights_warming"]),
            f'{s["contrails"]["n_flights_forming_contrails"]:,} form persistent contrails',
        ),
        _tile("kpi-rerouted", "flights rerouted (level change)", _fmt_int(a["n_rerouted"]), rerouted_sub),
        _tile(
            "kpi-ef-reduction",
            "warming contrail forcing removed",
            _fmt_energy_abs(warm_removed),
            f"{warm_pct:.0f}% of the {_fmt_energy_abs(warm0)} from warming contrails (main case)",
            "y",
        ),
        _tile("kpi-fuel", "fuel change", f'{a["extra_fuel_pct"]:+.3f}%', fuel_sub, "y"),
        _tile(*net_tile, "y"),
        _tile(
            "kpi-overload-baseline",
            "overloaded sector-hours, baseline",
            _fmt_int(sec["n_overloaded_sector_hours_baseline"]),
            accent="p",
        ),
        _tile(
            "kpi-overload-avoidance",
            "overloaded sector-hours, with avoidance",
            _fmt_int(sec["n_overloaded_sector_hours_scenario"]),
            accent="p",
        ),
        _tile(*new_tile, "p"),
    ]
    return '<div class="tiles">' + "".join(tiles) + "</div>"


def _rerouted_ids(r: RunResult) -> pd.DataFrame:
    d = r.avoidance.decisions
    return d[d["chosen_offset_ft"].fillna(0) != 0]


def _map(r: RunResult) -> go.Figure | None:
    rerouted = _rerouted_ids(r)
    traffic = r.traffic
    fig = go.Figure()

    # Contrail-forming segments (baseline).
    pw = r.baseline.per_waypoint
    hot = pw.loc[pw["ef_J"] > 0]
    if len(hot):
        pos = traffic.loc[hot.index, ["longitude", "latitude"]]
        pos = pos.iloc[:: max(1, len(pos) // 6000)]
        fig.add_trace(
            go.Scattergeo(
                lon=pos["longitude"], lat=pos["latitude"], mode="markers",
                marker={"size": 3, "color": _PURPLE, "opacity": 0.35},
                name="warming contrail (baseline)", hoverinfo="skip",
            )
        )
    if len(rerouted):
        by_flight = dict(tuple(traffic[traffic["flight_id"].isin(rerouted["flight_id"])].groupby("flight_id")))
        for offset, grp in rerouted.groupby("chosen_offset_ft"):
            lon: list = []
            lat: list = []
            for fid in grp["flight_id"]:
                f = by_flight[fid].iloc[::5]
                lon += list(f["longitude"]) + [None]
                lat += list(f["latitude"]) + [None]
            fig.add_trace(
                go.Scattergeo(
                    lon=lon, lat=lat, mode="lines", line={"width": 1.8, "color": OFFSET_COLOURS.get(int(offset), _NAVY_SOFT)},
                    name=f"rerouted {int(offset):+,} ft ({len(grp)})", hoverinfo="name",
                )
            )
    if not fig.data:
        return None
    lon_all, lat_all = traffic["longitude"], traffic["latitude"]
    fig.update_geos(
        projection_type="mercator", showcountries=True, countrycolor="#D5DFE7",
        showland=True, landcolor="#F4F7F9", showocean=True, oceancolor="#FFFFFF",
        lonaxis_range=[lon_all.min() - 2, lon_all.max() + 2],
        lataxis_range=[lat_all.min() - 2, lat_all.max() + 2],
        resolution=50,
    )
    fig.update_layout(
        height=560, margin={"l": 0, "r": 0, "t": 10, "b": 0},
        legend={"orientation": "h", "y": -0.02},
    )
    fig.update_geos(coastlinecolor="#D5DFE7", framecolor=_GRID)
    _style_fig(fig)
    return fig


def _offset_histogram(r: RunResult) -> go.Figure | None:
    d = _rerouted_ids(r)
    if d.empty:
        return None
    counts = d["chosen_offset_ft"].astype(int).value_counts().sort_index()
    fig = go.Figure(
        go.Bar(
            x=[f"{o:+,} ft" for o in counts.index], y=counts.values,
            marker_color=[OFFSET_COLOURS.get(int(o), _NAVY_SOFT) for o in counts.index],
        )
    )
    fig.update_layout(
        height=300, margin={"l": 50, "r": 10, "t": 10, "b": 40},
        yaxis_title="flights", xaxis_title="chosen cruise level change",
    )
    fig.update_yaxes(dtick=1 if counts.max() < 8 else None)
    _style_fig(fig)
    return fig


def _top_sectors(r: RunResult, n: int = 10) -> pd.DataFrame:
    t = r.comparison.table
    if t.empty:
        return pd.DataFrame()
    g = t.groupby("sector_id").agg(
        added=("delta_entries", "sum"),
        peak_added=("delta_entries", "max"),
        capacity=("capacity", "first"),
        over_base=("baseline_overload", "sum"),
        over_avoid=("scenario_overload", "sum"),
        newly=("newly_overloaded", "sum"),
    )
    g = g[g["added"] > 0].sort_values(["added", "peak_added"], ascending=False).head(n)
    return g.join(r.grid.describe().set_index("sector_id"))


def _sector_chart(r: RunResult, top: pd.DataFrame) -> go.Figure | None:
    if top.empty:
        return None
    ids = list(top.index[:4])
    t = r.comparison.table
    hours = pd.date_range(t["hour"].min(), t["hour"].max(), freq="h")
    fig = make_subplots(
        rows=len(ids), cols=1, shared_xaxes=True, vertical_spacing=0.06,
        subplot_titles=[_sector_label(top.loc[i], i) for i in ids],
    )
    for k, sid in enumerate(ids, start=1):
        s = t[t["sector_id"] == sid].set_index("hour").reindex(hours)
        s[["baseline_entries", "scenario_entries"]] = s[["baseline_entries", "scenario_entries"]].fillna(0)
        cap = float(top.loc[sid, "capacity"])
        fig.add_trace(go.Scatter(x=hours, y=s["baseline_entries"], mode="lines+markers",
                                 line={"color": _BASE}, name="baseline", legendgroup="b",
                                 showlegend=k == 1), row=k, col=1)
        fig.add_trace(go.Scatter(x=hours, y=s["scenario_entries"], mode="lines+markers",
                                 line={"color": _AVOID}, name="with avoidance", legendgroup="a",
                                 showlegend=k == 1), row=k, col=1)
        fig.add_trace(go.Scatter(x=[hours[0], hours[-1]], y=[cap, cap], mode="lines",
                                 line={"color": _PURPLE, "dash": "dash"}, name="capacity",
                                 legendgroup="c", showlegend=k == 1), row=k, col=1)
    fig.update_yaxes(title_text="entries / h", rangemode="tozero")
    fig.update_layout(
        height=190 * len(ids) + 80, margin={"l": 60, "r": 10, "t": 30, "b": 30},
        legend={"orientation": "h", "y": 1.08},
    )
    _style_fig(fig)
    fig.update_annotations(font={"family": _FONT, "color": _NAVY, "size": 12})
    return fig


def _sector_label(row: pd.Series, sid) -> str:
    return (
        f"Sector {int(sid)}: lon {row['lon_min']:.1f} to {row['lon_max']:.1f}, "
        f"lat {row['lat_min']:.1f} to {row['lat_max']:.1f}, FL{int(row['fl_min'])}-{int(row['fl_max'])}"
    )


def _top_table(top: pd.DataFrame) -> str:
    if top.empty:
        return _empty("No sector received additional traffic.")
    head = (
        "<tr><th>Sector</th><th>Area</th><th>Levels</th><th>Added entries</th>"
        "<th>Peak added / h</th><th>Capacity / h</th><th>Overloaded h, baseline</th>"
        "<th>Overloaded h, avoidance</th></tr>"
    )
    rows = []
    for sid, x in top.iterrows():
        rows.append(
            f"<tr><td>{int(sid)}</td>"
            f"<td>{x['lon_min']:.1f}..{x['lon_max']:.1f} E, {x['lat_min']:.1f}..{x['lat_max']:.1f} N</td>"
            f"<td>FL{int(x['fl_min'])}-{int(x['fl_max'])}</td>"
            f"<td>{int(x['added']):+d}</td><td>{int(x['peak_added']):+d}</td>"
            f"<td>{int(x['capacity'])}</td><td>{int(x['over_base'])}</td><td>{int(x['over_avoid'])}</td></tr>"
        )
    return f"<table>{head}{''.join(rows)}</table>"


def _method(r: RunResult) -> str:
    sc = r.scenario
    s = r.summary
    offsets = ", ".join(f"{o:+,}" for o in sc.offsets_ft)
    co2 = s["avoidance"]["co2_ef_J_per_kg_co2"]
    settings = s["run_settings"]
    traffic = "synthetic" if settings["traffic_source"] == "generated" else "user-supplied"
    return f"""
<ul>
<li>The run covers {s['n_flights']:,} {traffic} flights on {html.escape(sc.date)}.</li>
<li>Contrails are modelled with CoCiP and fuel with the PS aircraft performance model
in pycontrails {html.escape(settings['versions']['pycontrails'])}. For the
{settings['baseline_segments_below_grid']:,} of {settings['baseline_segments']:,} baseline
segments starting below the meteorological grid, PS uses standard-atmosphere temperature
and assumes zero wind.</li>
<li><b>Avoidance</b>: for each flight whose contrail warms the climate, cruise level changes of
{offsets} ft are tried over the part of the cruise that formed contrails (plus a 5 minute margin).
The option with the lowest sum of contrail energy forcing and the energy-forcing equivalent of the
extra CO2 ({co2:.2e} J per kg CO2, 100-year horizon) is kept, if it beats the baseline.
Only vertical changes are made; each flight is optimised on its own.</li>
<li><b>Sectors</b>: a regular grid of {sc.cell_deg} degree cells and {sc.layer_fl} flight-level
layers between FL{sc.fl_min} and FL{sc.fl_max} ({s['sectors']['n_sectors']:,} sectors), not real
sectorisation. Load is the number of sector entries per hour. Capacity is the baseline
{sc.capacity_percentile:g}th percentile of hourly entries times {sc.capacity_factor:g}; a sector-hour
is overloaded when entries exceed capacity. Traffic outside the grid is not counted.</li>
</ul>
<p class="note"><b>Limits.</b> Contrail forcing is uncertain by a factor of two or more (humidity
fields, soot). The main case applies no efficacy factor to contrails, and the CO2 equivalence depends
on the time horizon: the <a href="#robustness">robustness check</a> shows the other choices. Capacities are derived from the baseline, so they say where load grows, not where
real controllers would refuse it. Flights are not re-sequenced and no air traffic control
constraint is applied to the level changes. Sectors are simplified and the
figures are illustrative, the method is the point.</p>
"""


def write_report(run_result: RunResult, path) -> Path:
    """Write the single-file HTML report of ``run_result`` to ``path``."""
    r = run_result
    path = Path(path)
    top = _top_sectors(r)

    figs = [
        ("map", _map(r), "No flight was rerouted and no warming contrail formed in this run."),
        ("hist", _offset_histogram(r), "No flight was rerouted."),
        ("sectors", _sector_chart(r, top), "No sector received additional traffic."),
    ]
    first = True
    parts: dict[str, str] = {}
    for key, fig, fallback in figs:
        if fig is None:
            parts[key] = _empty(fallback)
        else:
            parts[key] = _fig_html(fig, first)
            first = False

    s = r.summary
    settings = s["run_settings"]
    weather = {"era5": "ERA5 reanalysis", "synthetic": "Synthetic weather", "given": "Supplied weather"}
    window = "17:00 to 21:00 UTC departures" if settings["light"] else "All departures"
    body = f"""
<p class="sub"><b>{html.escape(r.scenario.date)} · {weather[s['weather']]} · {window} ·
Contrail age limit of {settings['max_age_hours']} hours</b></p>
<p class="lead">Some flights leave long-lived contrails that trap heat. Flying a few thousand feet
higher or lower while crossing a humid layer can avoid most of that warming, at the cost of a little
extra fuel. But moving flights between levels also moves load between air traffic sectors. This
report asks: if the flights with warming contrails change level, how much climate benefit is gained,
and do any sectors become overloaded? It uses a sample of traffic on a regular
sector grid, so the figures are illustrative; the ranges show how much they move with the main
modelling choices.</p>
{report_text.toc()}
<h2 id="key-figures">Key figures</h2>
{_tiles(r)}
{report_text.robustness(r.summary)}
{report_text.how_it_works(r.summary)}
<h2 id="results-map">Where flights were rerouted</h2>
<p class="note">Lines: flights that change level, coloured by the chosen offset. Dots: baseline
positions where a warming contrail formed.</p>
{parts['map']}
<h2 class="y" id="results-offsets">Chosen level changes</h2>
{parts['hist']}
<h2 id="results-sectors">Hourly sector entries, most affected sectors</h2>
<p class="note">The four sectors with the largest added load, baseline against avoidance, with
the capacity line.</p>
{parts['sectors']}
<h2 class="p" id="results-top">Top 10 sectors by added load</h2>
{_top_table(top)}
<h2 class="y" id="method">Method and limits</h2>
<div class="method">{_method(r)}</div>
<p class="note">Details: <a href="#appendix-a">appendices A to I</a>.</p>
{report_text.appendices(r.summary)}
"""
    footer = f"""<footer><div class="bar"></div>
<div>Built by <a href="{_REPO_URL}">Improba</a> &middot; <a href="{_REPO_URL}">github.com/Improba/atm-contrail-demo</a></div>
<div class="meta">Total run time {sum(r.timings.values()):.0f} s, sector backend: {html.escape(r.summary['backend'])}.</div>
</footer>
"""
    doc = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Contrail avoidance and sector load</title>"
        '<link rel="preconnect" href="https://fonts.googleapis.com">'
        f'<link rel="stylesheet" href="{_FONT_URL}">'
        f"<style>{CSS}{report_text.CSS}</style></head><body>"
        f'<header class="top"><div class="logo">{_logo_svg()}</div>'
        '<h1>Contrail avoidance and sector load</h1><div class="bar"></div></header>'
        f"<main>{body}</main>{footer}</body></html>"
    )
    path.write_text(doc, encoding="utf-8")
    return path
