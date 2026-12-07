"""Self-contained HTML report of one pipeline run."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .pipeline import RunResult

#: Colour per chosen offset (feet): colour-blind safe, distinct lightness.
OFFSET_COLOURS = {-4000: "#1b5e8a", -2000: "#6fb1d6", 2000: "#e8a33d", 4000: "#b5530f"}
_BASE = "#6b7280"
_AVOID = "#0f766e"
_ALERT = "#c2410c"

CSS = """
:root{--ink:#1f2933;--muted:#5f6b76;--line:#e3e7eb;--bg:#fafbfc;--card:#fff}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);line-height:1.55;
 font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:1.7rem;margin:0 0 6px}
h2{font-size:1.2rem;margin:40px 0 10px;padding-bottom:6px;border-bottom:1px solid var(--line)}
p.lead{font-size:1.05rem;color:var(--muted);max-width:760px}
.tiles{display:grid;grid-template-columns:repeat(auto-fill,minmax(200px,1fr));gap:12px;margin:22px 0}
.tile{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:14px 16px}
.tile .v{font-size:1.6rem;font-weight:650;font-variant-numeric:tabular-nums}
.tile .l{font-size:.85rem;color:var(--muted)}
.tile .s{font-size:.8rem;color:var(--muted);margin-top:2px}
table{border-collapse:collapse;width:100%;font-size:.9rem;background:var(--card)}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);text-align:right}
th:first-child,td:first-child{text-align:left}
th{color:var(--muted);font-weight:600}
.note{color:var(--muted);font-size:.9rem}
.empty{padding:20px;border:1px dashed var(--line);border-radius:8px;color:var(--muted)}
ul{padding-left:20px}
footer{margin-top:40px;color:var(--muted);font-size:.8rem}
"""


def _tile(tid: str, label: str, value: str, sub: str = "") -> str:
    sub_html = f'<div class="s">{html.escape(sub)}</div>' if sub else ""
    return (
        f'<div class="tile" id="{tid}"><div class="v">{html.escape(value)}</div>'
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


def _tiles(r: RunResult) -> str:
    s = r.summary
    a = s["avoidance"]
    sec = s["sectors"]
    net = a["net_change_J"]
    net_word = "net cooling" if net < 0 else ("net warming" if net > 0 else "no change")
    tiles = [
        _tile("kpi-flights", "flights simulated", _fmt_int(s["n_flights"])),
        _tile(
            "kpi-warming",
            "flights forming warming contrails",
            _fmt_int(s["contrails"]["n_flights_warming"]),
            f'{s["contrails"]["n_flights_forming_contrails"]:,} form persistent contrails',
        ),
        _tile(
            "kpi-rerouted",
            "flights rerouted (level change)",
            _fmt_int(a["n_rerouted"]),
            f'{100 * a["share_rerouted"]:.1f}% of all flights',
        ),
        _tile(
            "kpi-ef-reduction",
            "net contrail energy forcing, before → after",
            f'{_fmt_energy(a["contrail_ef_before_J"])} → {_fmt_energy(a["contrail_ef_after_J"])}',
            "negative means the remaining contrails cool on balance",
        ),
        _tile("kpi-fuel", "extra fuel", f'{a["extra_fuel_pct"]:+.2f}%', f'{a["extra_fuel_kg"]:+,.0f} kg'),
        _tile("kpi-net", "net climate effect", _fmt_energy(net), f"{net_word} (contrails + CO2)"),
        _tile(
            "kpi-overload-baseline",
            "overloaded sector-hours, baseline",
            _fmt_int(sec["n_overloaded_sector_hours_baseline"]),
        ),
        _tile(
            "kpi-overload-avoidance",
            "overloaded sector-hours, with avoidance",
            _fmt_int(sec["n_overloaded_sector_hours_scenario"]),
        ),
        _tile(
            "kpi-newly-overloaded",
            "newly overloaded sector-hours",
            _fmt_int(sec["newly_overloaded"]),
            f'{sec["resolved_overloaded"]:,} resolved',
        ),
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
                marker={"size": 4, "color": _ALERT, "opacity": 0.6},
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
                    lon=lon, lat=lat, mode="lines", line={"width": 1.6, "color": OFFSET_COLOURS.get(int(offset), "#444")},
                    name=f"rerouted {int(offset):+,} ft ({len(grp)})", hoverinfo="name",
                )
            )
    if not fig.data:
        return None
    lon_all, lat_all = traffic["longitude"], traffic["latitude"]
    fig.update_geos(
        projection_type="mercator", showcountries=True, countrycolor="#c9d1d9",
        showland=True, landcolor="#f3f4f1", showocean=True, oceancolor="#eaf1f6",
        lonaxis_range=[lon_all.min() - 2, lon_all.max() + 2],
        lataxis_range=[lat_all.min() - 2, lat_all.max() + 2],
        resolution=50,
    )
    fig.update_layout(
        height=560, margin={"l": 0, "r": 0, "t": 10, "b": 0},
        legend={"orientation": "h", "y": -0.02}, paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def _offset_histogram(r: RunResult) -> go.Figure | None:
    d = _rerouted_ids(r)
    if d.empty:
        return None
    counts = d["chosen_offset_ft"].astype(int).value_counts().sort_index()
    fig = go.Figure(
        go.Bar(
            x=[f"{o:+,} ft" for o in counts.index], y=counts.values,
            marker_color=[OFFSET_COLOURS.get(int(o), "#444") for o in counts.index],
        )
    )
    fig.update_layout(
        height=300, margin={"l": 50, "r": 10, "t": 10, "b": 40},
        yaxis_title="flights", xaxis_title="chosen cruise level change",
        plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_yaxes(gridcolor="#e3e7eb", dtick=1 if counts.max() < 8 else None)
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
                                 line={"color": _ALERT, "dash": "dash"}, name="capacity",
                                 legendgroup="c", showlegend=k == 1), row=k, col=1)
    fig.update_yaxes(title_text="entries / h", gridcolor="#e3e7eb", rangemode="tozero")
    fig.update_layout(
        height=190 * len(ids) + 80, margin={"l": 60, "r": 10, "t": 30, "b": 30},
        plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)", legend={"orientation": "h", "y": 1.08},
    )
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
    weather = {"era5": "ERA5 reanalysis", "synthetic": "a small synthetic weather field"}.get(
        s["weather"], "user-supplied weather")
    return f"""
<ul>
<li><b>Traffic</b>: {s['n_flights']:,} synthetic flights between major European airports
(realistic airports, volumes and daily profile, not real flight plans), date {html.escape(sc.date)}.</li>
<li><b>Weather</b>: {weather}. Contrails are modelled with CoCiP and fuel with the PS aircraft
performance model, both from the open-source pycontrails library.</li>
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
fields, soot). No efficacy factor is applied to contrails, and the CO2 equivalence depends on the
time horizon. Capacities are derived from the baseline, so they say where load grows, not where
real controllers would refuse it. Flights are not re-sequenced and no air traffic control
constraint is applied to the level changes. This is a demonstration of the method, not a
forecast.</p>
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

    body = f"""
<h1>Contrail avoidance and sector load</h1>
<p class="lead">Some flights leave long-lived contrails that trap heat. Flying a few thousand feet
higher or lower while crossing a humid layer can avoid most of that warming, at the cost of a little
extra fuel. But moving flights between levels also moves load between air traffic sectors. This
report asks: if the flights with warming contrails change level, how much climate benefit is gained,
and do any sectors become overloaded?</p>
{_tiles(r)}
<h2>Where flights were rerouted</h2>
<p class="note">Lines: flights that change level, coloured by the chosen offset. Dots: baseline
positions where a warming contrail formed.</p>
{parts['map']}
<h2>Chosen level changes</h2>
{parts['hist']}
<h2>Hourly sector entries, most affected sectors</h2>
<p class="note">The four sectors with the largest added load, baseline against avoidance, with
the capacity line.</p>
{parts['sectors']}
<h2>Top 10 sectors by added load</h2>
{_top_table(top)}
<h2>Method and limits</h2>
{_method(r)}
<footer>Generated by atm-contrail-demo. Total run time {sum(r.timings.values()):.0f} s,
sector backend: {html.escape(r.summary['backend'])}.</footer>
"""
    doc = (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        "<title>Contrail avoidance and sector load</title>"
        f"<style>{CSS}</style></head><body><main>{body}</main></body></html>"
    )
    path.write_text(doc, encoding="utf-8")
    return path
