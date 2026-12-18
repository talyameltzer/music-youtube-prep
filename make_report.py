#!/usr/bin/env python3
"""Build report.html from the CSV reports in an output folder.

One section per video: a player that switches between the original and the processed
audio (keeping your place), the moments worth a listen (click a time to jump there),
before/after loudness and peaks, and the compression grid as a heatmap.

Usage:
  python make_report.py OUTPUT_DIR [--sources ORIGINALS_DIR]

--sources is only needed for reports written before the original's path was recorded.
prep_for_youtube.py runs this automatically at the end of every run.
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from urllib.parse import quote

# Diverging palette for the heatmap: blue = within the ceiling, red = over it.
STOPS = ["#1757ac", "#84b9f3", "#efefef", "#f4a3a3", "#c62a2b"]

LOUD_RANGE = (-32.0, -8.0)    # LUFS axis of the loudness gauge
PEAK_RANGE = (-8.0, 10.0)     # dBTP axis of the peak gauges


# ---------------------------------------------------------------- helpers

def esc(s) -> str:
    return html.escape(str(s), quote=True)


def num(s, default=None):
    try:
        return float(s)
    except (TypeError, ValueError):
        return default


def signed(x: float) -> str:
    x = 0.0 if round(x, 1) == 0 else x          # no "-0.0"
    return f"{x:+.1f}".replace("-", "−")


def plain(x: float) -> str:
    x = 0.0 if round(x, 1) == 0 else x          # no "-0.0"
    return f"{x:.1f}".replace("-", "−")


def clock(sec: float) -> str:
    m, s = divmod(int(round(sec)), 60)
    return f"{m}:{s:02d}"


def with_clock(text: str) -> str:
    """'from 781.0s, ...' -> 'from 13:01, ...'"""
    text = re.sub(r"from (\d+(?:\.\d+)?)s\b", lambda m: "from " + clock(float(m.group(1))), text)
    return re.sub(r"(\d+(?:\.\d+)?)s\b", r"\1 s", text)


def href(target: Path, base: Path) -> str:
    try:
        rel = os.path.relpath(target.resolve(), base.resolve())
    except ValueError:                       # Windows: different drives (C: and D:)
        return target.resolve().as_uri().replace("#", "%23")
    return "/".join(quote(p) for p in Path(rel).parts)   # '#' in names must be escaped


def hex_rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


def lerp_color(t: float) -> str:
    t = min(1.0, max(0.0, t)) * (len(STOPS) - 1)
    i = min(int(t), len(STOPS) - 2)
    a, b, f = hex_rgb(STOPS[i]), hex_rgb(STOPS[i + 1]), t - i
    return "#%02x%02x%02x" % tuple(round(a[k] + (b[k] - a[k]) * f) for k in range(3))


def ink_for(bg: str) -> str:
    r, g, b = (c / 255 for c in hex_rgb(bg))
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return "#191919" if lum > 0.45 else "#ffffff"


def pos(x: float, rng) -> float:
    lo, hi = rng
    return round(100 * (min(hi, max(lo, x)) - lo) / (hi - lo), 2)


# ---------------------------------------------------------------- loading

def load(out_dir: Path, sources: Path | None):
    with open(out_dir / "report.csv", newline="", encoding="utf-8") as fh:
        videos = list(csv.DictReader(fh))
    grid = defaultdict(list)
    gpath = out_dir / "compression_grid.csv"
    if gpath.exists():
        with open(gpath, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                grid[row["file"]].append(row)
    moments = defaultdict(list)
    cpath = out_dir / "checkpoints.csv"
    if cpath.exists():
        with open(cpath, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                moments[row["file"]].append(row)
    for v in videos:
        src = v.get("source") or ""
        if not src and sources:
            src = str(sources / v["file"])
        v["_src"] = Path(src) if src and Path(src).exists() else None
        out = out_dir / v["file"]
        v["_out"] = out if out.exists() and (v["_src"] is None or out.resolve() != v["_src"].resolve()) else None
        v["_grid"] = grid.get(v["file"], [])
        v["_moments"] = sorted(moments.get(v["file"], []), key=lambda r: num(r["seconds"], 0))
    return videos


# ---------------------------------------------------------------- pieces

def status_of(v, floor, ceiling):
    issues = []
    if num(v["after_I"], 0) < floor:
        issues.append("quieter than the floor")
    if num(v["after_TP_all"], 0) > ceiling + 0.2:
        issues.append("peak over the limit")
    if v.get("notes"):
        issues.append("see notes")
    return issues


def badge(issues):
    if issues:
        return '<span class="status warn" title="%s"><span aria-hidden="true">!</span> Check</span>' % esc("; ".join(issues))
    return '<span class="status ok"><span aria-hidden="true">&#10003;</span> OK</span>'


def gauge(rng, markers, band=None, line=None, over=None, ticks=()):
    """A horizontal scale with markers. markers: (value, css class, tooltip)."""
    parts = ['<div class="gauge">']
    if over is not None:
        parts.append(f'<div class="g-over" style="left:{pos(over, rng)}%"></div>')
    if band:
        a, b = pos(band[0], rng), pos(band[1], rng)
        parts.append(f'<div class="g-band" style="left:{a}%;width:{b - a}%"></div>')
    if line is not None:
        parts.append(f'<div class="g-line" style="left:{pos(line, rng)}%"></div>')
    for t in ticks:
        lab = f"{t:+d}".replace("-", "\u2212") if t else "0"
        parts.append(f'<div class="g-tick" style="left:{pos(t, rng)}%"><span>{lab}</span></div>')
    vals = [m[0] for m in markers if "m-after" in m[1] or "m-before" in m[1]]
    if len(vals) == 2:
        a, b = sorted(pos(x, rng) for x in vals)
        parts.append(f'<div class="g-move" style="left:{a}%;width:{b - a}%"></div>')
    for x, cls, tip in markers:
        parts.append(f'<div class="g-mark {cls}" style="left:{pos(x, rng)}%" title="{esc(tip)}"></div>')
    parts.append("</div>")
    return "".join(parts)


def metrics(v, target, floor, ceiling):
    bI, aI = num(v["before_I"], 0), num(v["after_I"], 0)
    rows = []
    rows.append(("Loudness", "integrated, LUFS",
                 gauge(LOUD_RANGE, [(bI, "m-before", f"before {plain(bI)} LUFS"),
                                    (aI, "m-after", f"after {plain(aI)} LUFS")],
                       band=(floor, target), line=target, ticks=(-30, -25, -20, -14, -10)),
                 plain(bI), plain(aI), aI >= floor,
                 f"goal {plain(target)}, not below {plain(floor)}"))
    for key, label, sub in (("music", "True peak", "music, dBTP"),
                            ("all", "True peak", "whole video, dBTP")):
        b = num(v[f"before_TP_{key}"], 0)
        bo = num(v[f"boosted_TP_{key}"], b)
        a = num(v[f"after_TP_{key}"], 0)
        marks = [(b, "m-before", f"before {signed(b)} dBTP")]
        if abs(bo - a) >= 0.15:
            marks.append((bo, "m-boost", f"after the boost, before compression / applause handling {signed(bo)} dBTP"))
        marks.append((a, "m-after", f"after {signed(a)} dBTP"))
        rows.append((label, sub,
                     gauge(PEAK_RANGE, marks, line=ceiling, over=ceiling, ticks=(-6, -3, 0, 3, 6, 9)),
                     signed(b), signed(a), a <= ceiling + 0.2,
                     f"limit {signed(ceiling)}" + (f" &middot; boost alone: {signed(bo)}" if abs(bo - a) >= 0.15 else "")))
    out = ['<div class="metrics">']
    for label, sub, g, b, a, ok, cap in rows:
        icon = ('<span class="ok-ink" title="within the goal">&#10003;</span>' if ok
                else '<span class="warn-ink" title="outside the goal">!</span>')
        out.append(f'''<div class="metric">
  <div class="m-label"><b>{label}</b><small>{sub}</small></div>
  <div class="m-gauge">{g}<div class="m-cap">{cap}</div></div>
  <div class="m-vals"><span class="before">{b}</span><span class="arrow" aria-label="to">&rarr;</span><b>{a}</b>{icon}</div>
</div>''')
    out.append("</div>")
    return "\n".join(out)


def processing(v):
    boost = num(v["boost_dB"], 0)
    ratio, thr = num(v.get("comp_ratio")), num(v.get("comp_threshold"))
    comp = (f"ratio <b>{ratio:g}:1</b> on levels above <b>{plain(thr)} dB</b>" if ratio and thr is not None
            else "off &mdash; peaks were already within the limit")
    applause = with_clock(v.get("applause") or "")
    applause = applause.replace("-", "−") if applause else "&mdash;"
    fade = with_clock(v.get("fade") or "") or "&mdash;"
    items = [("Boost", f"<b>{signed(boost)} dB</b>"),
             ("Compressor", comp),
             ("Closing applause", esc(applause) if applause != "&mdash;" else applause),
             ("Fade-out", esc(fade) if fade != "&mdash;" else fade)]
    lim = v.get("limiter") or ""
    if lim and lim != "off":
        items.append(("Limiter", esc(with_clock(lim).replace("-", "−"))))
    return '<dl class="proc">' + "".join(f"<dt>{k}</dt><dd>{d}</dd>" for k, d in items) + "</dl>"


def moments_panel(v, idx):
    notes = [n.strip() for n in (v.get("notes") or "").split(";") if n.strip()]
    ms = v["_moments"]
    if not notes and not ms:
        return '<aside class="moments empty"><h3>Moments to check</h3><p>Nothing flagged.</p></aside>'
    out = [f'<aside class="moments"><h3><span class="dot" aria-hidden="true">!</span> Moments to check '
           f'<span class="count">{len(ms)}</span></h3>']
    for n in notes:
        out.append(f'<p class="note"><b>Note:</b> {esc(n)}</p>')
    if ms:
        out.append('<ol>')
        for m in ms:
            s = num(m["seconds"], 0)
            out.append(f'<li><button class="jump" data-player="{idx}" data-t="{s}" '
                       f'title="Play from {esc(m["time"])}">{esc(m["time"])} <span aria-hidden="true">&#9654;</span></button>'
                       f'<div><b>{esc(m["what"]).capitalize()}</b><span>{esc(m["detail"])}</span></div></li>')
        out.append('</ol><p class="hint">Click a time to play from there. Switch between Original and Processed to compare.</p>')
    out.append('</aside>')
    return "\n".join(out)


def heatmap(v, ceiling):
    rows = v["_grid"]
    if not rows:
        return ""
    thrs = sorted({num(r["threshold_dB"]) for r in rows}, reverse=True)
    ratios = sorted({num(r["ratio"]) for r in rows})
    cell = {(num(r["threshold_dB"]), num(r["ratio"])): r for r in rows}
    tps = [num(r["TP_music_after"]) for r in rows]
    lo, hi = min(tps + [ceiling - 0.5]), max(tps + [ceiling + 0.5])

    def color(tp):
        if tp <= ceiling:
            return lerp_color(0.5 * (tp - lo) / (ceiling - lo))
        return lerp_color(0.5 + 0.5 * (tp - ceiling) / (hi - ceiling))

    head = "".join(f"<th>{r:g}</th>" for r in ratios)
    body = []
    for t in thrs:
        tds = []
        for q in ratios:
            r = cell.get((t, q))
            if r is None:
                tds.append("<td></td>")
                continue
            tp = num(r["TP_music_after"])
            bg = color(tp)
            cls = ["used"] if r.get("used") == "yes" else []
            if tp > ceiling:
                cls.append("over")
            tip = f"threshold {plain(t)} dB, ratio {q:g}: peak {signed(tp)} dBTP, loudness {plain(num(r['I_music_after']))} LUFS"
            tds.append(f'<td class="{" ".join(cls)}" style="background:{bg};color:{ink_for(bg)}" title="{esc(tip)}">{signed(tp)}</td>')
        body.append(f"<tr><th>{plain(t)}</th>{''.join(tds)}</tr>")
    used = next((r for r in rows if r.get("used") == "yes"), None)
    used_txt = (f"Outlined: the setting used (ratio {num(used['ratio']):g}, threshold {plain(num(used['threshold_dB']))} dB)."
                if used else "No compression was used.")
    return f'''<details class="grid">
  <summary>Compression options &mdash; music peak for each threshold &times; ratio</summary>
  <p class="grid-cap">True peak of the music (dBTP) after the boost and compressor. Blue cells stay within {signed(ceiling)}; red ones go over. {used_txt} Hover a cell for its loudness.</p>
  <table class="heat"><thead><tr><th class="corner">threshold&nbsp;\\ ratio</th>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>
</details>'''


def player(v, idx, base):
    src, out = v["_src"], v["_out"]
    first = out or src
    if first is None:
        return '<div class="player missing">Video files not found next to this report.</div>'
    btn = []
    if src:
        btn.append(f'<button data-src="{href(src, base)}" class="{"" if out else "on"}">Original</button>')
    if out:
        btn.append(f'<button data-src="{href(out, base)}" class="on">Processed</button>')
    links = []
    if src:
        links.append(f'<a href="{href(src, base)}" target="_blank">Open original</a>')
    if out:
        links.append(f'<a href="{href(out, base)}" target="_blank">Open processed</a>')
    return f'''<div class="player" id="p{idx}">
  <video controls preload="metadata" src="{href(first, base)}#t=0.5"></video>
  <div class="player-bar"><div class="ab" role="group" aria-label="Audio version">{"".join(btn)}</div>
  <div class="links">{" &middot; ".join(links)}</div></div>
</div>'''


# ---------------------------------------------------------------- page

def run_line(out_dir: Path) -> str:
    """Method, command and code version of the run, from run_info.json (if present)."""
    path = out_dir / "run_info.json"
    if not path.exists():
        return ""
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return ""
    code = info.get("code") or {}
    ver = ""
    if code.get("git_commit"):
        ver = f" &middot; code {esc(code['git_commit'][:7])}"
        if code.get("git_branch"):
            ver += f" on {esc(code['git_branch'])}"
        if code.get("uncommitted_changes"):
            ver += " (with uncommitted changes)"
    return (f'<p class="run">Method <b>{esc(info.get("method", "?"))}</b>{ver} &middot; '
            f'<code>{esc(info.get("command", ""))}</code> &middot; '
            f'<a href="run_info.json" target="_blank">all run details</a></p>')


def build(out_dir: Path, sources: Path | None = None, target=-14.0, floor=-17.0) -> Path:
    videos = load(out_dir, sources)
    ceiling = num(next((r["ceiling"] for v in videos for r in v["_grid"]), None), 1.0)
    base = out_dir

    overview = []
    sections = []
    for i, v in enumerate(videos):
        name = Path(v["file"]).stem
        issues = status_of(v, floor, ceiling)
        ratio = num(v.get("comp_ratio"))
        comp = f"{ratio:g}:1 above {plain(num(v['comp_threshold']))} dB" if ratio else "off"
        fade = "fade" if (v.get("fade") or "").startswith(tuple("0123456789")) else "no fade"
        nm = len(v["_moments"])
        overview.append(f'''<tr><td><a href="#v{i}">{esc(name)}</a></td>
<td class="n">{plain(num(v["before_I"], 0))} &rarr; <b>{plain(num(v["after_I"], 0))}</b></td>
<td class="n">{signed(num(v["after_TP_all"], 0))}</td><td>{comp}</td><td>{fade}</td>
<td class="n">{f'<span class="pill">{nm}</span>' if nm else '&mdash;'}</td><td>{badge(issues)}</td></tr>''')
        sections.append(f'''<section class="video" id="v{i}">
<header><h2>{esc(name)}</h2>{badge(issues)}</header>
<div class="top">
  {player(v, i, base)}
  {moments_panel(v, i)}
</div>
<div class="facts">
  <div><h3>Before &rarr; after</h3>{metrics(v, target, floor, ceiling)}</div>
  <div><h3>What was done</h3>{processing(v)}</div>
</div>
{heatmap(v, ceiling)}
</section>''')

    page = TEMPLATE.format(
        run=run_line(out_dir),
        title=esc(f"YouTube prep - {out_dir.resolve().name}"),
        folder=esc(out_dir.resolve().name),
        when=f"{datetime.now().day} {datetime.now():%b %Y, %H:%M}",
        n=len(videos),
        target=plain(target), floor=plain(floor), ceiling=signed(ceiling),
        overview="\n".join(overview),
        sections="\n".join(sections),
        css=CSS, js=JS)
    path = out_dir / "report.html"
    path.write_text(page, encoding="utf-8")
    return path


CSS = """
:root{--page:#f9f9f9;--card:#fff;--ink:#191919;--ink2:#666;--line:#e7e7e7;--axis:#c2c2c2;
--accent:#1757ac;--warn:#fbb315;--warn-bg:#fff7e3;--warn-ink:#8a5a00;--good:#0aac23;--good-ink:#006c10;
--over:#fbe3e3;--band:#d7e8fb}
@media (prefers-color-scheme:dark){:root{--page:#0b0b0b;--card:#191919;--ink:#efefef;--ink2:#9c9c9c;
--line:#303030;--axis:#474747;--accent:#84b9f3;--warn-bg:#2b2310;--warn-ink:#fbb315;--good-ink:#3ccf55;
--over:#3a1d1d;--band:#16314f}}
*{box-sizing:border-box}
body{margin:0;background:var(--page);color:var(--ink);font:15px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 24px 80px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:19px;margin:0}h3{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--ink2);margin:0 0 12px}
.sub{color:var(--ink2);margin:0 0 6px}
.run{color:var(--ink2);font-size:13px;margin:0 0 24px}
.run code{font-size:12px;background:var(--line);padding:1px 5px;border-radius:4px}
.sub+.card{margin-top:18px}
a{color:var(--accent)}
.card,.video{background:var(--card);border:1px solid var(--line);border-radius:12px}
.card{padding:8px 0;margin-bottom:32px;overflow-x:auto}
table.over{width:100%;border-collapse:collapse;font-size:14px}
table.over th{font-size:12px;font-weight:600;color:var(--ink2);text-align:left;padding:8px 16px;border-bottom:1px solid var(--line)}
table.over td{padding:8px 16px;border-bottom:1px solid var(--line)}
table.over tr:last-child td{border-bottom:0}
td.n{font-variant-numeric:tabular-nums;white-space:nowrap}
.pill{display:inline-block;min-width:24px;text-align:center;background:var(--warn);color:#0b0b0b;border-radius:10px;padding:0 7px;font-weight:600;font-size:13px}
.status{display:inline-flex;gap:5px;align-items:center;font-size:13px;font-weight:600;padding:2px 9px;border-radius:999px;white-space:nowrap}
.status.ok{color:var(--good-ink);background:color-mix(in srgb,var(--good) 14%,transparent)}
.status.warn{color:var(--warn-ink);background:var(--warn-bg);border:1px solid var(--warn)}
.video{padding:24px;margin-bottom:28px;scroll-margin-top:16px}
.video header{display:flex;align-items:center;gap:12px;margin-bottom:18px}
.top{display:grid;grid-template-columns:minmax(0,1.45fr) minmax(280px,1fr);gap:20px;align-items:start}
.player video{width:100%;aspect-ratio:16/9;background:#000;border-radius:8px;display:block}
.player.missing{padding:40px;text-align:center;color:var(--ink2);border:1px dashed var(--axis);border-radius:8px}
.player-bar{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-top:10px;flex-wrap:wrap;font-size:14px}
.ab{display:inline-flex;border:1px solid var(--axis);border-radius:8px;overflow:hidden}
.ab button{font:inherit;font-size:14px;border:0;background:transparent;color:var(--ink);padding:6px 16px;cursor:pointer}
.ab button+button{border-left:1px solid var(--axis)}
.ab button.on{background:var(--ink);color:var(--card);font-weight:600}
.moments{background:var(--warn-bg);border:1px solid var(--warn);border-left:6px solid var(--warn);border-radius:10px;padding:16px 18px}
.moments.empty{background:transparent;border:1px dashed var(--axis);color:var(--ink2)}
.moments h3{color:var(--warn-ink);display:flex;align-items:center;gap:8px}
.moments.empty h3{color:var(--ink2)}
.moments .dot{display:inline-grid;place-items:center;width:18px;height:18px;border-radius:50%;background:var(--warn);color:#0b0b0b;font-size:12px}
.moments .count{margin-left:auto;font-size:12px;color:var(--warn-ink)}
.moments ol{list-style:none;margin:0;padding:0}
.moments li{display:flex;gap:12px;align-items:flex-start;padding:8px 0;border-top:1px solid color-mix(in srgb,var(--warn) 35%,transparent)}
.moments li:first-child{border-top:0}
.moments li div{display:flex;flex-direction:column;font-size:14px}
.moments li span{color:var(--ink2);font-size:13px}
.jump{white-space:nowrap;font:inherit;font-variant-numeric:tabular-nums;font-weight:600;font-size:14px;min-width:68px;padding:4px 8px;border-radius:6px;border:1px solid var(--warn);background:var(--card);color:var(--ink);cursor:pointer}
.jump:hover,.jump:focus-visible{background:var(--warn);color:#0b0b0b}
.note{margin:0 0 10px;font-size:14px}
.hint{margin:10px 0 0;font-size:12px;color:var(--ink2)}
.facts{display:grid;grid-template-columns:minmax(0,1.6fr) minmax(240px,1fr);gap:28px;margin-top:26px}
.metric{display:grid;grid-template-columns:130px minmax(0,1fr) 150px;gap:14px;align-items:center;padding:10px 0;border-top:1px solid var(--line)}
.metric:first-child{border-top:0}
.m-label b{display:block;font-size:14px}.m-label small{color:var(--ink2);font-size:12px}
.m-vals{font-variant-numeric:tabular-nums;display:flex;gap:6px;align-items:baseline;justify-content:flex-end;white-space:nowrap}
.m-vals .before{color:var(--ink2)}.m-vals .arrow{color:var(--ink2)}.m-vals b{font-size:17px}
.ok-ink{color:var(--good-ink);font-weight:700}.warn-ink{color:var(--warn-ink);font-weight:700}
.m-cap{font-size:12px;color:var(--ink2);margin-top:16px}
.gauge{position:relative;height:8px;background:var(--line);border-radius:4px;margin-top:6px}
.g-band{position:absolute;top:0;bottom:0;background:var(--band)}
.g-over{position:absolute;top:0;bottom:0;right:0;background:var(--over);border-radius:0 4px 4px 0}
.g-line{position:absolute;top:-5px;bottom:-5px;width:2px;margin-left:-1px;background:var(--ink)}
.g-tick{position:absolute;top:9px;width:0}
.g-tick span{position:absolute;left:0;transform:translateX(-50%);font-size:10px;color:var(--ink2);white-space:nowrap}
.g-move{position:absolute;top:3px;height:2px;background:var(--ink2)}
.g-mark{position:absolute;top:50%;width:14px;height:14px;margin:-7px 0 0 -7px;border-radius:50%;box-shadow:0 0 0 2px var(--card)}
.m-before{background:var(--card);border:2px solid var(--ink2)}
.m-after{background:var(--accent)}
.m-boost{width:10px;height:10px;margin:-5px 0 0 -5px;background:var(--card);border:2px dashed #c62a2b}
.legend{display:flex;gap:18px;flex-wrap:wrap;font-size:13px;color:var(--ink2);margin:0 0 24px}
.legend span{display:inline-flex;align-items:center;gap:6px}
.legend i{display:inline-block;position:relative;width:14px;height:14px;border-radius:50%}
.legend i.m-boost{width:10px;height:10px}
.legend i.sw{width:18px;height:10px;border-radius:2px}
dl.proc{margin:0;display:grid;grid-template-columns:auto 1fr;gap:8px 14px;font-size:14px}
dl.proc dt{color:var(--ink2)}dl.proc dd{margin:0}
details.grid{margin-top:22px;border-top:1px solid var(--line);padding-top:14px}
details.grid summary{cursor:pointer;font-weight:600;font-size:14px;color:var(--ink2)}
.grid-cap{font-size:13px;color:var(--ink2);max-width:760px}
table.heat{border-collapse:separate;border-spacing:2px;font-variant-numeric:tabular-nums;font-size:13px}
table.heat th{font-weight:600;color:var(--ink2);padding:4px 8px;font-size:12px}
table.heat thead th{text-align:center}table.heat tbody th{text-align:right}
table.heat th.corner{font-weight:400}
table.heat td{width:58px;height:34px;text-align:center;border-radius:3px}
table.heat td.used{outline:3px solid var(--ink);outline-offset:-3px;font-weight:700}
@media (max-width:860px){.top,.facts{grid-template-columns:1fr}.metric{grid-template-columns:1fr}.m-vals{justify-content:flex-start}}
"""

JS = """
document.querySelectorAll('.player').forEach(p=>{
  const v=p.querySelector('video');
  p.querySelectorAll('.ab button').forEach(b=>b.addEventListener('click',()=>{
    if(b.classList.contains('on'))return;
    const t=v.currentTime, playing=!v.paused;
    p.querySelectorAll('.ab button').forEach(x=>x.classList.toggle('on',x===b));
    v.src=b.dataset.src;
    v.addEventListener('loadedmetadata',()=>{v.currentTime=t;if(playing)v.play();},{once:true});
  }));
});
document.querySelectorAll('.jump').forEach(b=>b.addEventListener('click',()=>{
  const p=document.getElementById('p'+b.dataset.player); if(!p)return;
  const v=p.querySelector('video'), t=Math.max(0,parseFloat(b.dataset.t)-2);
  const go=()=>{v.currentTime=t;v.play();};
  if(v.readyState>=1)go();else v.addEventListener('loadedmetadata',go,{once:true});
  p.scrollIntoView({behavior:'smooth',block:'nearest'});
}));
document.querySelectorAll('video').forEach(v=>v.addEventListener('play',()=>{
  document.querySelectorAll('video').forEach(o=>{if(o!==v)o.pause();});
}));
"""

TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{css}</style></head>
<body><main>
<h1>YouTube prep &mdash; {folder}</h1>
<p class="sub">{n} videos &middot; made {when} &middot; goal {target} LUFS (not below {floor}) &middot; true-peak limit {ceiling} dBTP</p>
{run}
<div class="card"><table class="over">
<thead><tr><th>Video</th><th>Loudness (LUFS)</th><th>Peak after</th><th>Compression</th><th>Ending</th><th>To check</th><th>Status</th></tr></thead>
<tbody>{overview}</tbody></table></div>
<div class="legend">
<span><i class="m-before"></i> before</span>
<span><i class="m-boost"></i> after boost alone (no compression)</span>
<span><i class="m-after"></i> after processing</span>
<span><i class="sw" style="background:var(--band)"></i> loudness goal</span>
<span><i class="sw" style="background:var(--over)"></i> over the peak limit</span>
</div>
{sections}
</main><script>{js}</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", help="output folder containing report.csv")
    ap.add_argument("--sources", help="folder with the original videos (for older reports)")
    a = ap.parse_args()
    path = build(Path(a.out_dir), Path(a.sources) if a.sources else None)
    print(f"Report page: {path}")


if __name__ == "__main__":
    main()
