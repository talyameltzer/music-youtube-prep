#!/usr/bin/env python3
"""Build evaluation.html from evaluation.json (written by evaluate.py).

Usage:  python evaluation_page.py EVALUATION_DIR
"""
from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from eval_metrics import BANDS
from make_report import clock, esc, href, plain, signed, with_clock

FLOOR, TARGET, CEILING = -17.0, -14.0, 1.0

# Scorecard rows: (group, rows). better: high | low | zero | target | None (no "best").
ROWS = [
    ("Ready for YouTube", [
        dict(key="I", label="Loudness", unit="LUFS", better="target", fmt=plain,
             passes=lambda v: v >= FLOOR, band=(FLOOR, TARGET),
             note="goal −14, not below −17"),
        dict(key="TP", label="True peak, whole video", unit="dBTP", better=None, fmt=signed,
             passes=lambda v: v <= CEILING + 0.05, band=(None, CEILING),
             note="limit +1.0, closing applause included"),
        dict(key="TP_music", label="True peak, music", unit="dBTP", better=None, fmt=signed,
             passes=lambda v: v <= CEILING + 0.05, band=(None, CEILING),
             note="limit +1.0, music only"),
    ]),
    ("How much of the dynamics was kept", [
        dict(key="delta_LRA", label="Loudness range change", unit="LU", better="zero", fmt=signed,
             note="how much the gap between soft and loud passages narrowed; closer to 0 is better"),
        dict(key="gain_riding", label="Gain riding", unit="dB", better="low", fmt=plain,
             note="how much the level was pushed up and down over time, beyond the boost"),
        dict(key="max_reduction", label="Deepest turn-down", unit="dB", better="low", fmt=plain,
             note="how far the most compressed moment was turned down below the full boost"),
        dict(key="delta_PLR", label="Peak-to-loudness change", unit="dB", better="zero", fmt=signed,
             note="how much the peaks were flattened relative to the average level"),
    ]),
    ("Any audible damage", [
        dict(key="sdr_median", label="Distortion ratio, typical", unit="dB", better="high", fmt=plain,
             note="how much of the sound is still the original, rescaled; higher is cleaner. AAC encoding alone allows about 44"),
        dict(key="sdr_worst5", label="Distortion ratio, worst 5%", unit="dB", better="high", fmt=plain,
             note="the same, in the least clean 5% of the music"),
        dict(key="tone_max", label="Largest tone change", unit="dB", better="low", fmt=plain,
             note="biggest change in any frequency band, compared at equal level"),
        dict(key="clipped_samples", label="Samples over full scale", unit="", better="low", fmt=lambda v: f"{v:.0f}",
             note="samples at or past 0 dBFS; a +1.0 ceiling allows a few. They clip if a player can't handle them"),
    ]),
    ("Agreement with manual", [
        dict(key="vs_manual_I", label="Loudness vs manual", unit="LU", better="zero", fmt=signed,
             note="difference in overall loudness from the manual version"),
        dict(key="vs_manual_LRA", label="Loudness range vs manual", unit="LU", better="zero", fmt=signed,
             note="positive = kept more of the dynamics than the manual version"),
        dict(key="vs_manual_gain_corr", label="Gain curve match", unit="", better="high", fmt=lambda v: f"{v:.2f}",
             note="1 = turns the music up and down exactly like the manual version"),
        dict(key="vs_manual_gain_gap", label="Gain curve gap", unit="dB", better="low", fmt=plain,
             note="typical difference from the manual version's gain over time"),
    ]),
    ("For reference", [
        dict(key="boost_fitted", label="Boost", unit="dB", better=None, fmt=signed,
             note="level added to the passages compression left alone, measured from the output"),
    ]),
]


def _vals(videos, method, key):
    out = []
    for i, v in enumerate(videos):
        x = v["metrics"].get(method, {}).get(key)
        if x is not None and np.isfinite(x):
            out.append((i, v["file"], float(x)))
    return out


def _score(better, values):
    """Lower is better. Deviations are scored per video before the median, so opposite errors
    (-5 and +5) can't cancel out."""
    v = np.asarray(values, dtype=float)
    per_video = {"high": -v, "low": v, "zero": np.abs(v), "target": np.abs(v - TARGET)}[better]
    return float(np.median(per_video))


def strip(row, method, color, vals, lo, hi):
    """Tiny dot plot: one dot per video on the row's shared scale, median tick."""
    W, H, P = 150, 22, 5
    def x(v):
        return P + (W - 2 * P) * (min(hi, max(lo, v)) - lo) / (hi - lo or 1)
    parts = [f'<svg class="strip" viewBox="0 0 {W} {H}" width="{W}" height="{H}" aria-hidden="true">']
    band = row.get("band")
    if band:
        a = x(band[0]) if band[0] is not None else P
        b = x(band[1]) if band[1] is not None else W - P
        parts.append(f'<rect x="{a:.1f}" y="3" width="{max(0, b - a):.1f}" height="{H - 6}" class="goal"/>')
    parts.append(f'<line x1="{P}" x2="{W - P}" y1="{H / 2}" y2="{H / 2}" class="axis"/>')
    for i, name, v in vals:
        parts.append(f'<a href="#v{i}"><circle cx="{x(v):.1f}" cy="{H / 2}" r="3.6" fill="{color}">'
                     f'<title>{esc(Path(name).stem)}: {row["fmt"](v)} {row["unit"]}</title></circle></a>')
    if vals:
        mx = x(float(np.median([v for _, _, v in vals])))
        parts.append(f'<line x1="{mx:.1f}" x2="{mx:.1f}" y1="2" y2="{H - 2}" class="med"/>')
    parts.append("</svg>")
    return "".join(parts)


def scorecard(data):
    methods, videos = data["methods"], data["videos"]
    has_manual = any(m["name"] == "manual" for m in methods)
    head = "".join(f'<th class="{"yard" if m.get("yardstick") else ""}"><span class="sw" style="background:{m["color"]}">'
                   f'</span>{esc(m["label"])}{"<small>yardstick, not ranked</small>" if m.get("yardstick") else ""}</th>'
                   for m in methods)
    body = []
    for group, rows in ROWS:
        if group == "Agreement with manual" and not has_manual:
            continue
        body.append(f'<tr class="group"><th colspan="{len(methods) + 1}">{group}</th></tr>')
        for row in rows:
            per = {m["name"]: _vals(videos, m["name"], row["key"]) for m in methods}
            allv = [v for vs in per.values() for _, _, v in vs]
            if not allv:
                continue
            lo, hi = min(allv), max(allv)
            if row.get("band"):
                lo = min(lo, *(b for b in row["band"] if b is not None))
                hi = max(hi, *(b for b in row["band"] if b is not None))
            pad = (hi - lo) * 0.08 or 0.5
            lo, hi = lo - pad, hi + pad
            meds = {n: float(np.median([v for _, _, v in vs])) for n, vs in per.items() if vs}
            best = set()
            yard = {m["name"] for m in methods if m.get("yardstick")}
            ranked = {n: md for n, md in meds.items() if n not in yard}
            # Rank only on the videos every ranked method has, so a method with fewer (or easier)
            # videos can't win by its selection.
            common = set.intersection(*({i for i, _, _ in per[n]} for n in ranked)) if ranked else set()
            if row["better"] and len(ranked) > 1 and common:
                scores = {n: _score(row["better"], [v for i, _, v in per[n] if i in common]) for n in ranked}
                top = min(scores.values())
                best = {n for n, s in scores.items() if s - top <= 0.05}
                if len(best) == len(ranked):
                    best = set()
            cells = []
            for m in methods:
                vs = per[m["name"]]
                if not vs:
                    cells.append('<td class="na">&mdash;</td>')
                    continue
                med = meds[m["name"]]
                extra = ""
                if "passes" in row:
                    k = sum(1 for _, _, v in vs if row["passes"](v))
                    cls = "all" if k == len(vs) else "some"
                    extra = f'<span class="pass {cls}">{k}/{len(vs)} pass</span>'
                tag = '<span class="best-tag">best</span>' if m["name"] in best else ""
                cls = "best" if m["name"] in best else ("yard" if m.get("yardstick") else "")
                cells.append(f'<td class="{cls}">'
                             f'<div class="cell"><div class="num"><b>{row["fmt"](med)}</b> '
                             f'<small>{row["unit"]}</small>{tag}{extra}</div>'
                             f'{strip(row, m["name"], m["color"], vs, lo, hi)}</div></td>')
            body.append(f'<tr><th class="metric">{row["label"]}<small>{row["note"]}</small></th>{"".join(cells)}</tr>')
    return (f'<div class="card"><table class="score"><thead><tr><th class="corner">Median over videos '
            f'&middot; dots are videos (click one). "Best" compares each video\'s distance from the goal, '
            f'on the videos all methods share</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>')


def gain_chart(i, video, methods):
    """Gain over time relative to the full boost, one line per method; click to play from there."""
    curves = {m["name"]: video["curves"].get(m["name"]) for m in methods if video["curves"].get(m["name"])}
    if not curves:
        return ""
    n = max(len(c) for c in curves.values())
    vals = [v for c in curves.values() for v in c if v is not None]
    lo_v = float(np.floor(min(-2.0, min(vals, default=-2.0))))
    hi_v = float(np.ceil(max(0.5, max(vals, default=0.5))))
    W, H, L, R, T, B = 1000, 220, 44, 12, 12, 26
    pw, ph = W - L - R, H - T - B
    def x(t):
        return L + pw * t / max(1, n)
    def y(v):
        return T + ph * (hi_v - v) / (hi_v - lo_v)
    g = [f'<svg class="chart" viewBox="0 0 {W} {H}" data-player="{i}" data-dur="{n}" '
         f'data-l="{L / W:.4f}" data-r="{(W - R) / W:.4f}" role="img" '
         f'aria-label="Gain over time for each method">']
    step_y = 1.0 if hi_v - lo_v <= 6 else 2.0
    for v in np.arange(hi_v, lo_v - 0.01, -step_y):
        v = float(v)
        cls = "zero" if v == 0 else "grid"
        g.append(f'<line x1="{L}" x2="{W - R}" y1="{y(v):.1f}" y2="{y(v):.1f}" class="{cls}"/>'
                 f'<text x="{L - 6}" y="{y(v) + 4:.1f}" class="yl">{signed(v) if v else "0"}</text>')
    step = 60 if n <= 900 else 120
    for t in range(0, n + 1, step):
        g.append(f'<text x="{x(t):.1f}" y="{H - 6}" class="xl">{clock(t)}</text>')
    for mo in video["moments"]:
        g.append(f'<line x1="{x(mo["t"]):.1f}" x2="{x(mo["t"]):.1f}" y1="{T}" y2="{T + ph}" class="mark"/>')
    for m in sorted(methods, key=lambda m: m["name"] != "manual"):
        c = curves.get(m["name"])
        if not c:
            continue
        d, pen = [], "M"
        for t, v in enumerate(c):
            if v is None:
                pen = "M"
                continue
            d.append(f"{pen}{x(t):.1f},{y(v):.1f}")
            pen = "L"
        cls = "line manual" if m["name"] == "manual" else "line"
        g.append(f'<path d="{" ".join(d)}" stroke="{m["color"]}" class="{cls}"><title>{esc(m["label"])}</title></path>')
    g.append("</svg>")
    legend = "".join(f'<span><i class="{"manual" if m["name"] == "manual" else ""}" style="background:{m["color"]}"></i>{esc(m["label"])}</span>'
                     for m in methods if m["name"] in curves)
    return (f'<div class="chart-wrap"><h3>Gain over time, relative to the full boost</h3>'
            f'<p class="cap">0 = the full boost, which passages left alone by compression receive. '
            f'Below 0 = turned down there by compression. '
            f'A method that compresses nearly all the music (a low threshold) has no such untouched passages: '
            f'its gain keeps rising as the music gets quieter, so its quietest moments can go above 0. '
            f'Breaks in the lines are near-silences (e.g. pauses between movements), left out for every method. '
            f'Gray lines mark moments to check. Click the chart to play from that point.</p>'
            f'<div class="legend">{legend}</div>{"".join(g)}</div>')


def moments_panel(i, video, methods):
    label = {m["name"]: m["label"] for m in methods}
    color = {m["name"]: m["color"] for m in methods}
    ms = video["moments"]
    if not ms:
        return '<aside class="moments empty"><h3>Moments to check</h3><p>Nothing flagged for any method.</p></aside>'
    out = [f'<aside class="moments"><h3><span class="dot" aria-hidden="true">!</span> Moments to check '
           f'<span class="count">{len(ms)}</span></h3><ol>']
    for mo in ms:
        chips = []
        for e in mo["entries"]:
            n = e["method"]
            chips.append(f'<button class="jump" data-player="{i}" data-method="{esc(n)}" data-t="{mo["t"]}" '
                         f'title="Play {esc(label[n])} from {clock(mo["t"])}">'
                         f'<span class="sw" style="background:{color[n]}"></span>{esc(label[n])} '
                         f'<span aria-hidden="true">&#9654;</span></button>'
                         f'<span class="det">{esc(e["text"])}</span>')
        out.append(f'<li><div class="when">{clock(mo["t"])}</div><div><b>{esc(mo["kind"].capitalize())}</b>'
                   f'<div class="chips">{"".join(chips)}</div></div></li>')
    out.append('</ol><p class="hint">Click a method to hear its version from just before the moment, '
               'then switch versions to compare.</p></aside>')
    return "\n".join(out)


def player(i, video, methods, base):
    btns = [f'<button data-src="{href(Path(video["original"]), base)}" data-method="original" data-off="0" class="on">'
            f'<span class="sw" style="background:#fff;border:1px solid var(--axis)"></span>Original</button>']
    for m in methods:
        p = video["versions"].get(m["name"])
        if p:
            off = (video["metrics"].get(m["name"], {}).get("offset_ms") or 0) / 1000
            btns.append(f'<button data-src="{href(Path(p), base)}" data-method="{esc(m["name"])}" data-off="{off:.4f}">'
                        f'<span class="sw" style="background:{m["color"]}"></span>{esc(m["label"])}</button>')
    return (f'<div class="player" id="p{i}"><video controls preload="metadata" '
            f'src="{href(Path(video["original"]), base)}#t=0.5"></video>'
            f'<div class="ab" role="group" aria-label="Version">{"".join(btns)}</div></div>')


TONE_TIP = ("Change in each frequency band compared with the original, measured in 5-second windows at equal "
            "level and then taken as the median, so turning loud passages down doesn't count as an EQ change. "
            "Positive = that band is more prominent.")


def tip(label, text):
    """A label that shows text as a tip on hover or keyboard focus."""
    return (f'<span class="tip" tabindex="0">{label}'
            f'<span class="tip-text" role="tooltip">{esc(text)}</span></span>')


DETAIL_LABELS = {"boost_dB": "boost", "compressor": "compressor", "applause": "closing applause",
                 "fade": "fade-out", "notes": "notes"}
DETAIL_SKIP = {"comp_threshold", "comp_ratio"}          # already in "compressor"


def _detail_value(k, v):
    if k == "boost_dB" and isinstance(v, (int, float)):
        return f"{signed(v)} dB"
    if isinstance(v, list):
        return "; ".join(str(x) for x in v) or "none"
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def what_was_done(video, methods):
    """What each method did for this video (its own record), one row per method."""
    rows = []
    for m in methods:
        d = (video.get("details") or {}).get(m["name"])
        if not d:
            continue
        parts = [f'<span class="k">{esc(DETAIL_LABELS.get(k, k.replace("_", " ")))}</span> '
                 f'{esc(with_clock(_detail_value(k, v)))}'
                 for k, v in d.items() if k not in DETAIL_SKIP and v not in (None, "", [])]
        rows.append(f'<tr><th><span class="sw" style="background:{m["color"]}"></span>{esc(m["label"])}</th>'
                    f'<td>{" &middot; ".join(parts)}</td></tr>')
    if not rows:
        return ""
    return (f'<table class="vt done"><thead><tr><th colspan="2">What each method did</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table>')


def numbers(video, methods):
    ms = [m for m in methods if m["name"] in video["metrics"]]
    head = "<th>Original</th>" + "".join(
        f'<th><span class="sw" style="background:{m["color"]}"></span>{esc(m["label"])}</th>' for m in ms)
    ref = video["reference"]
    out = []
    for group, rows in ROWS:
        for row in rows:
            vals = [video["metrics"][m["name"]].get(row["key"]) for m in ms]
            if all(v is None for v in vals):
                continue
            r0 = ref.get(row["key"])
            cells = [f'<td>{row["fmt"](r0) if r0 is not None else ""}</td>']
            cells += [f'<td>{row["fmt"](v) if v is not None else "&mdash;"}</td>' for v in vals]
            out.append(f'<tr><th>{tip(row["label"], row["note"])} <small>{row["unit"]}</small></th>{"".join(cells)}</tr>')
    tone = []
    for m in ms:
        mt = video["metrics"][m["name"]]
        tone.append(f'<tr><th><span class="sw" style="background:{m["color"]}"></span>{esc(m["label"])}</th>'
                    + "".join(f'<td>{signed(mt.get("tone_" + b, 0))}</td>'
                              for b in ("bass", "low_mids", "mids", "presence", "air")) + "</tr>")
    return (f'<details class="nums"><summary>All numbers for this video</summary>{what_was_done(video, methods)}'
            f'<table class="vt"><thead><tr><th></th>{head}</tr></thead><tbody>{"".join(out)}</tbody></table>'
            f'<table class="vt"><thead><tr><th>{tip("Tone change, dB", TONE_TIP)}</th>'
            + "".join(f'<th>{tip(name, f"{lo:g}–{hi:g} Hz")}</th>' for name, lo, hi in BANDS)
            + f'</tr></thead><tbody>{"".join(tone)}</tbody></table></details>')


def build(out_dir: Path) -> Path:
    data = json.loads((out_dir / "evaluation.json").read_text(encoding="utf-8"))
    methods, videos = data["methods"], data["videos"]
    legend = []
    for m in methods:
        info = Path(m.get("output", "")) / "run_info.json"
        link = f' &middot; <a href="{href(info, out_dir)}" target="_blank">run details</a>' if info.exists() else ""
        legend.append(f'<li><span class="sw" style="background:{m["color"]}"></span><b>{esc(m["label"])}</b> '
                      f'&mdash; {esc(m.get("description", ""))}{link}</li>')
    sections = []
    for i, v in enumerate(videos):
        nm = len(v["moments"])
        sections.append(f'''<details class="video" id="v{i}"><summary><h2>{esc(Path(v["file"]).stem)}</h2>
<span class="pill">{nm} to check</span></summary>
<div class="top">{player(i, v, methods, out_dir)}{moments_panel(i, v, methods)}</div>
{gain_chart(i, v, methods)}
{numbers(v, methods)}
</details>''')
    run = data.get("run", {})
    code = run.get("code") or {}
    ver = ""
    if code.get("git_commit"):
        ver = f' &middot; code {esc(code["git_commit"][:7])} on {esc(code.get("git_branch") or "?")}'
        if code.get("uncommitted_changes"):
            ver += " (with uncommitted changes)"
    created = datetime.fromisoformat(data["created"])
    page = TEMPLATE.format(
        title=esc(f"Evaluation - {out_dir.resolve().name}"),
        n=len(videos), m=len(methods),
        when=f"{created.day} {created:%b %Y, %H:%M}",
        legend="".join(legend),
        run=f'<p class="run"><code>{esc(run.get("command", ""))}</code>{ver} &middot; '
            f'<a href="run_info.json" target="_blank">all run details</a></p>',
        scorecard=scorecard(data), sections="\n".join(sections), css=CSS, js=JS)
    path = out_dir / "evaluation.html"
    path.write_text(page, encoding="utf-8")
    return path


CSS = """
:root{--page:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--line:#e7e7e7;--axis:#c2c2c2;--accent:#1757ac;
--warn:#fbb315;--warn-bg:#fff7e3;--warn-ink:#8a5a00;--good-ink:#006c10;--best:#eef5fd;--goal:#dcebfb}
@media (prefers-color-scheme:dark){:root{--page:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#303030;
--axis:#474747;--accent:#84b9f3;--warn-bg:#2b2310;--warn-ink:#fbb315;--good-ink:#3ccf55;--best:#16314f;--goal:#16314f}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:1240px;margin:0 auto;padding:32px 24px 80px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:0;display:inline}
h3{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--ink2);margin:0 0 10px}
.sub{color:var(--ink2);margin:0 0 6px}.run{color:var(--ink2);font-size:13px;margin:0 0 14px}
.run code{font-size:12px;background:var(--line);padding:1px 5px;border-radius:4px}
a{color:var(--accent)}
.intro{max-width:860px;margin:0 0 10px}
ul.methods{list-style:none;padding:0;margin:0 0 22px;font-size:14px;color:var(--ink2)}
ul.methods li{margin:3px 0}ul.methods b{color:var(--ink)}
.sw{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:baseline}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;overflow-x:auto;margin-bottom:30px}
table.score{width:100%;border-collapse:collapse;font-size:14px}
table.score thead th{position:sticky;top:0;background:var(--card);font-size:13px;text-align:left;padding:10px 12px;border-bottom:1px solid var(--line);white-space:nowrap}
table.score th.corner{font-weight:400;color:var(--ink2);font-size:12px;white-space:normal}
tr.group th{text-align:left;font-size:12px;text-transform:uppercase;letter-spacing:.06em;color:var(--ink2);padding:16px 12px 6px;border-bottom:1px solid var(--line)}
th.metric{text-align:left;font-weight:600;padding:8px 12px;width:270px;vertical-align:top;border-bottom:1px solid var(--line)}
th.metric small{display:block;font-weight:400;color:var(--ink2);font-size:12px;line-height:1.35;margin-top:2px}
table.score td{padding:8px 12px;border-bottom:1px solid var(--line);vertical-align:top}
td.best{background:var(--best)}
td.yard .num{color:var(--ink2)}th.yard small{display:block;font-weight:400;color:var(--ink2);font-size:11px}
td.na{color:var(--ink2)}
.cell .num{font-variant-numeric:tabular-nums;white-space:nowrap}
.cell .num b{font-size:16px}.cell .num small{color:var(--ink2)}
.best-tag{margin-left:6px;font-size:11px;font-weight:700;color:var(--accent);text-transform:uppercase;letter-spacing:.04em}
.pass{display:block;font-size:12px;font-weight:600}.pass.all{color:var(--good-ink)}.pass.some{color:var(--warn-ink)}
svg.strip{display:block;margin-top:4px}
svg.strip .axis{stroke:var(--axis);stroke-width:1}svg.strip .goal{fill:var(--goal)}
svg.strip .med{stroke:var(--ink);stroke-width:2}
svg.strip circle{stroke:var(--card);stroke-width:1.2;cursor:pointer}
details.video{background:var(--card);border:1px solid var(--line);border-radius:12px;margin-bottom:12px;scroll-margin-top:12px}
details.video>summary{cursor:pointer;padding:14px 20px;display:flex;gap:12px;align-items:center;list-style:none}
details.video>summary::-webkit-details-marker{display:none}
details.video>summary::before{content:"\\25B8";color:var(--ink2);transition:transform .15s}
details.video[open]>summary::before{transform:rotate(90deg)}
details.video[open]{padding-bottom:20px}
details.video>*:not(summary){margin-left:20px;margin-right:20px}
.pill{font-size:12px;font-weight:600;background:var(--warn);color:#0b0b0b;border-radius:10px;padding:1px 8px}
.top{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(300px,1fr);gap:20px;align-items:start}
.player video{width:100%;aspect-ratio:16/9;background:#000;border-radius:8px;display:block}
.ab{display:flex;flex-wrap:wrap;gap:6px;margin-top:10px}
.ab button{font:inherit;font-size:14px;border:1px solid var(--axis);background:transparent;color:var(--ink);padding:5px 12px;border-radius:8px;cursor:pointer}
.ab button.on{background:var(--ink);color:var(--card);font-weight:600;border-color:var(--ink)}
.moments{background:var(--warn-bg);border:1px solid var(--warn);border-left:6px solid var(--warn);border-radius:10px;padding:14px 16px;max-height:520px;overflow:auto}
.moments.empty{background:transparent;border:1px dashed var(--axis)}
.moments h3{color:var(--warn-ink);display:flex;align-items:center;gap:8px}
.moments .dot{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;background:var(--warn);color:#0b0b0b;font-size:12px}
.moments .count{margin-left:auto;font-size:12px}
.moments ol{list-style:none;margin:0;padding:0}
.moments li{display:flex;gap:12px;padding:8px 0;border-top:1px solid color-mix(in srgb,var(--warn) 35%,transparent)}
.moments li:first-child{border-top:0}
.when{font-weight:700;font-variant-numeric:tabular-nums;min-width:42px}
.chips{display:grid;grid-template-columns:auto 1fr;gap:4px 8px;margin-top:4px;align-items:baseline}
.jump{font:inherit;font-size:13px;white-space:nowrap;padding:2px 8px;border-radius:6px;border:1px solid var(--axis);background:var(--card);color:var(--ink);cursor:pointer}
.jump:hover,.jump:focus-visible{border-color:var(--ink)}
.det{font-size:13px;color:var(--ink2)}
.hint{margin:8px 0 0;font-size:12px;color:var(--ink2)}
.chart-wrap{margin-top:22px}.cap{font-size:13px;color:var(--ink2);margin:-4px 0 6px}
.legend{display:flex;gap:16px;font-size:13px;color:var(--ink2);margin-bottom:4px}
.legend i{display:inline-block;width:16px;height:3px;border-radius:2px;margin-right:6px;vertical-align:middle}
svg.chart{width:100%;height:auto;cursor:crosshair;display:block}
svg.chart .grid{stroke:var(--line);stroke-width:1}svg.chart .zero{stroke:var(--axis);stroke-width:1.5}
svg.chart .mark{stroke:var(--axis);stroke-width:1;stroke-dasharray:3 3}
svg.chart .line{fill:none;stroke-width:2;stroke-linejoin:round}
svg.chart .line.manual{stroke-width:6;stroke-opacity:.35}
.legend i.manual{height:6px;opacity:.5}
svg.chart text{font-size:12px;fill:var(--ink2)}svg.chart .yl{text-anchor:end}svg.chart .xl{text-anchor:middle}
details.nums{margin-top:18px}details.nums summary{cursor:pointer;font-size:14px;font-weight:600;color:var(--ink2)}
table.vt{border-collapse:collapse;font-size:13px;margin-top:10px;font-variant-numeric:tabular-nums}
table.vt th,table.vt td{padding:4px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
table.vt th:first-child{text-align:left}
table.done td{text-align:left;white-space:normal;max-width:900px}table.done .k{color:var(--ink2)}table.vt small{color:var(--ink2);font-weight:400}
.tip{position:relative;cursor:help;border-bottom:1px dotted var(--ink2)}
.tip-text{display:none;position:absolute;left:0;top:calc(100% + 6px);z-index:10;width:300px;white-space:normal;
text-align:left;font-weight:400;font-size:13px;line-height:1.4;color:var(--card);background:var(--ink);
padding:8px 10px;border-radius:6px;box-shadow:0 4px 14px rgba(0,0,0,.18)}
.tip:hover .tip-text,.tip:focus .tip-text{display:block}
table.vt thead .tip-text{width:220px}
@media (max-width:900px){.top{grid-template-columns:1fr}}
"""

JS = """
// Times are converted through the original's timeline: a version that starts later or earlier
// (offset, seconds) still plays the same musical moment when switching or jumping.
function offOf(p){const b=p.querySelector('.ab button.on');return b?parseFloat(b.dataset.off||0):0;}
function switchTo(p, method, after){
  const v=p.querySelector('video'), b=p.querySelector('.ab button[data-method="'+method+'"]');
  if(!b){after&&after(v,offOf(p));return;}
  const tOrig=v.currentTime-offOf(p), playing=!v.paused, newOff=parseFloat(b.dataset.off||0);
  if(b.classList.contains('on')){if(after)after(v,newOff);return;}
  p.querySelectorAll('.ab button').forEach(x=>x.classList.toggle('on',x===b));
  v.src=b.dataset.src;
  v.addEventListener('loadedmetadata',()=>{if(after)after(v,newOff);else{v.currentTime=Math.max(0,tOrig+newOff);if(playing)v.play();}},{once:true});
}
function playAt(v,t){const go=()=>{v.currentTime=Math.max(0,t);v.play();};
  if(v.readyState>=1)go();else{v.addEventListener('loadedmetadata',go,{once:true});v.load();}}
document.querySelectorAll('.player').forEach(p=>p.querySelectorAll('.ab button').forEach(b=>
  b.addEventListener('click',()=>switchTo(p,b.dataset.method))));
document.querySelectorAll('.jump').forEach(b=>b.addEventListener('click',()=>{
  const p=document.getElementById('p'+b.dataset.player);
  switchTo(p,b.dataset.method,(v,off)=>playAt(v,parseFloat(b.dataset.t)-2+off));
  p.scrollIntoView({behavior:'smooth',block:'nearest'});
}));
document.querySelectorAll('svg.chart').forEach(c=>c.addEventListener('click',e=>{
  const r=c.getBoundingClientRect(), l=parseFloat(c.dataset.l), rr=parseFloat(c.dataset.r);
  const f=((e.clientX-r.left)/r.width-l)/(rr-l); if(f<0||f>1)return;
  const p=document.getElementById('p'+c.dataset.player);
  playAt(p.querySelector('video'),f*parseFloat(c.dataset.dur)+offOf(p));
}));
document.querySelectorAll('video').forEach(v=>v.addEventListener('play',()=>
  document.querySelectorAll('video').forEach(o=>{if(o!==v)o.pause();})));
function openHash(){const d=document.querySelector(location.hash||'#none');if(d&&d.tagName==='DETAILS'){d.open=true;d.scrollIntoView();}}
window.addEventListener('hashchange',openHash);openHash();
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{css}</style></head>
<body><main>
<h1>Comparing processing methods</h1>
<p class="sub">{n} videos &middot; {m} methods &middot; made {when}</p>
{run}
<p class="intro">Every method is measured against the <b>original</b>. The overall boost is taken out first, so the
numbers show what each method did beyond making the music louder. Loudness, the whole-video true peak and samples
over full scale cover the whole video, as YouTube sees it. Everything else covers the music only, up to the closing
applause.</p>
<p class="intro">The measures are <b>agnostic to the processing method</b>: they look only at the audio each method
produced, compared with the original, never at its settings or how it works. So every method, the manual version
included, is judged the same way, and a new method needs no changes to the measures. The &ldquo;What each method
did&rdquo; tables under each video are the methods' own records, shown for context; no measure uses them.</p>
<ul class="methods">{legend}</ul>
{scorecard}
<h3>Videos</h3>
{sections}
</main><script>{js}</script></body></html>
"""


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    print(f"Evaluation page: {build(Path(sys.argv[1]))}")
