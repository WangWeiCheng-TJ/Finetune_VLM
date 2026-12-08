"""Wave 12: build a self-contained offline HTML deck from the Wave 11 executive deck markdown.

    D:\\Program\\envs\\pytorch\\python.exe .staging/wave12_marp_and_roadmap/build_offline_deck.py
        [--deck-md .staging/wave11_paper_v2/tsmc_executive_deck_zh.md]
        [--paper-md .staging/wave11_paper_v2/technical_paper_v2_en.md]
        [--charts-dir results/all_21_runs_comparison]
        [--latency-md results/all_21_runs_comparison/latency_profile.md]
        [--out .staging/wave12_marp_and_roadmap/tsmc_deck_offline.html]

Inputs are read only. Per slide of the deck markdown (``## Slide N｜title``):

- ``**核心結論**`` becomes the headline banner, ``**重點**`` the bullet list, ``**講者備註**`` (and the slide-15
  ``**Q&A防守備忘**``) the presenter notes; ``**視覺版面**`` drives the visual column and is also kept in the notes
  so the presenter sees what the layout spec asked for.
- Charts: every ``<name>.png`` of ``CHART_FILES`` named in ``視覺版面`` is shown on that slide; a name preceded by
  ``背景`` in the same clause is a faint background. Each PNG is embedded once as a base64 data URI; repeated uses
  copy that URI at load time.
- KPI cards: the values inside ``數字卡(...)``; each card's caption is the first bullet that contains the value.
- Flow chips: every ``視覺版面`` clause with two or more `` → `` arrows.
- Tables: ``SLIDE_TABLES`` maps a slide to a table of the paper (``**Table N.**``) or of ``latency_profile.md``;
  the table is copied cell by cell, never retyped.

The HTML has no external resource (no ``http://`` / ``https://``, no ``<link>``, no web font). Keys: ArrowRight /
Space / PageDown next, ArrowLeft / PageUp previous, Home / End, N notes drawer, F fullscreen, G overview grid, Esc
closes the grid. The build asserts 15 slides, 4 embedded charts that match the PNG bytes and zero external URLs,
then writes ``tsmc_deck_offline.build.json`` (input SHA256, git commit, expected vs actual counts).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPECTED_SLIDES = 15
CHART_FILES = ("macro_f1_vs_swap_dnll.png", "per_category_f1_heatmap.png", "stitched_vs_native_lora.png",
               "unseen_escape_summary.png")
# slide -> (source, table id, kept columns or None for all). "paper" tables are found by their "**Table N.**" caption.
SLIDE_TABLES = {
    5: ("paper", "Table 6", None),
    6: ("paper", "Table 7", ["A", "B", "Task", "Only A", "Only B", "p", "Holm (21)", "Hardware"]),
    8: ("paper", "Table 1", None),
    10: ("paper", "Table 10", None),
    11: ("paper", "Table 11", None),
    12: ("paper", "Table 12", None),
    13: ("paper", "Table 4", None),
    14: ("latency", "latency_profile", ["variant", "解析度", "LLM視覺token", "KV cache(MiB)", "prefill總GFLOPs",
                                        "rel總量"]),
}
SLIDE_RE = re.compile(r"^## Slide (\d+)｜(.+)$", re.M)
FIELD_RE = re.compile(r"^\*\*(核心結論|視覺版面|重點|講者備註|Q&A防守備忘)\*\*(?:\([^)]*\))?[：:]?\s*(.*)$")
EXTERNAL_RE = re.compile(r"https?://|(?:src|href)\s*=\s*[\"']//|@import|<link\b", re.I)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inline_md(text: str) -> str:
    """Escape, then render the inline markdown the deck and paper tables use: **bold**, `code`, $math$."""
    out = html.escape(text, quote=False)
    out = re.sub(r"`([^`]+)`", r"<code>\1</code>", out)
    out = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", out)

    def math(m: re.Match) -> str:
        s = m.group(1).replace("\\ge", "≥").replace("\\le", "≤").replace("\\times", "×").replace("\\alpha", "α")
        s = re.sub(r"\^\{([^}]*)\}", r"<sup>\1</sup>", s)
        s = re.sub(r"_\{([^}]*)\}", r"<sub>\1</sub>", s)
        return f"<span class=\"math\">{s}</span>"

    return re.sub(r"\$([^$]+)\$", math, out)


def parse_deck(text: str) -> dict:
    title_m = re.search(r"^# (.+)$", text, re.M)
    assert title_m, "deck markdown needs a '# title' line"
    sub_m = re.search(r"^\*(.+)\*$", text, re.M)
    heads = list(SLIDE_RE.finditer(text))
    slides = []
    for i, h in enumerate(heads):
        body = text[h.end(): heads[i + 1].start() if i + 1 < len(heads) else len(text)]
        fields: dict[str, list[str]] = {}
        current = None
        for line in body.splitlines():
            stripped = line.strip()
            if stripped == "---":
                continue
            fm = FIELD_RE.match(stripped)
            if fm:
                current = fm.group(1)
                assert current not in fields, f"slide {h.group(1)}: field {current} appears twice"
                fields[current] = [fm.group(2)] if fm.group(2) else []
            elif current and stripped:
                fields[current].append(stripped)
        bullets = [ln[2:].strip() for ln in fields.get("重點", []) if ln.startswith("- ")]
        qa = [ln[2:].strip() for ln in fields.get("Q&A防守備忘", []) if ln.startswith("- ")]
        slide = {"num": int(h.group(1)), "title": h.group(2).strip(),
                 "conclusion": " ".join(fields.get("核心結論", [])), "layout": " ".join(fields.get("視覺版面", [])),
                 "bullets": bullets, "notes": " ".join(fields.get("講者備註", [])), "qa": qa}
        for key in ("conclusion", "layout", "notes"):
            assert slide[key], f"slide {slide['num']}: empty {key}"
        assert bullets, f"slide {slide['num']}: no bullets under **重點**"
        slides.append(slide)
    return {"title": title_m.group(1).strip(), "subtitle": sub_m.group(1).strip() if sub_m else "", "slides": slides}


def md_tables_after(text: str, start: int) -> list[str]:
    """The contiguous '|' lines of the first markdown table at or after ``start``."""
    lines = text[start:].splitlines()
    rows, seen = [], False
    for ln in lines:
        if ln.startswith("|"):
            rows.append(ln)
            seen = True
        elif seen:
            break
    assert rows, "no markdown table found"
    return rows


def parse_md_table(rows: list[str]) -> dict:
    def cells(ln: str) -> list[str]:
        return [c.strip() for c in ln.strip().strip("|").split("|")]

    header, sep, *body = rows
    align = ["right" if c.endswith(":") and not c.startswith(":") else "left" for c in cells(sep)]
    head = cells(header)
    data = [cells(r) for r in body]
    for r in data:
        assert len(r) == len(head), f"row width {len(r)} != header width {len(head)}: {r}"
    return {"header": head, "align": align, "rows": data}


def select_columns(table: dict, keep: list[str] | None) -> dict:
    if keep is None:
        return table
    idx = [table["header"].index(k) for k in keep]  # ValueError names a missing column
    return {"header": [table["header"][i] for i in idx], "align": [table["align"][i] for i in idx],
            "rows": [[r[i] for i in idx] for r in table["rows"]]}


def load_table(source: str, table_id: str, keep, paper_text: str, latency_text: str) -> dict:
    if source == "paper":
        m = re.search(r"^\*\*" + re.escape(table_id) + r"\.\*\*\s*(.*)$", paper_text, re.M)
        assert m, f"paper has no **{table_id}.** caption"
        table = parse_md_table(md_tables_after(paper_text, m.end()))
        caption, origin = m.group(1).strip(), f"Paper v2 {table_id}"
    else:
        table = parse_md_table(md_tables_after(latency_text, 0))
        caption, origin = "LLM prefill與KV cache解析式估算(每張圖128 text token)", "latency_profile.md"
    return {**select_columns(table, keep), "caption": caption, "origin": origin}


def flows_from_layout(layout: str) -> list[list[str]]:
    flows = []
    for clause in re.split(r"[；。]", layout):
        if clause.count(" → ") >= 2:
            chain = clause.split("：", 1)[1] if "：" in clause else clause
            flows.append([s.strip() for s in chain.split(" → ") if s.strip()])
    return flows


def kpis_from_layout(layout: str, bullets: list[str]) -> list[dict]:
    m = re.search(r"數字卡\(([^)]*)\)", layout)
    if not m:
        return []
    cards = []
    for value in [v.strip() for v in m.group(1).split(" / ")]:
        probe = value.replace(" of ", "/")
        hit = next((b for b in bullets if probe in b or value in b), None)
        assert hit, f"KPI value {value!r} is not in any bullet"
        cards.append({"value": value, "caption": hit.split("；")[0]})
    return cards


def charts_for(layout: str) -> list[dict]:
    uses = []
    for clause in re.split(r"[；。]", layout):
        for name in CHART_FILES:
            if name in clause:
                uses.append({"name": name, "background": "背景" in clause.split(name)[0]})
    return uses


def first_sentence(text: str) -> str:
    """Caption up to its first sentence end; the full caption stays in the source table."""
    m = re.search(r"(?<=[.。])\s", text)
    return text[:m.start()] if m else text


def render_table(t: dict, mark_unequal: bool) -> str:
    th = "".join(f"<th class=\"{a}\">{inline_md(h)}</th>" for h, a in zip(t["header"], t["align"]))
    trs = []
    for r in t["rows"]:
        unequal = mark_unequal and len(r) == 3 and r[1] != r[2]
        tds = "".join(f"<td class=\"{a}{' unequal' if unequal and j > 0 else ''}{' nw' if ' → ' in c else ''}\">"
                      f"{inline_md(c)}</td>"
                      for j, (c, a) in enumerate(zip(r, t["align"])))
        trs.append(f"<tr>{tds}</tr>")
    return (f"<figure class=\"tbl\"><table><thead><tr>{th}</tr></thead><tbody>{''.join(trs)}</tbody></table>"
            f"<figcaption>{inline_md(t['origin'])}：{inline_md(first_sentence(t['caption']))}</figcaption></figure>")


def render_slide(s: dict, chart_uri: dict, placed: set, table: dict | None, left_extra: str = "") -> tuple[str, list]:
    refs = []
    visual = []
    bg_html = ""
    kpis = kpis_from_layout(s["layout"], s["bullets"])
    if kpis:
        cards = "".join(f"<div class=\"kpi\"><div class=\"kpi-v\">{inline_md(k['value'])}</div>"
                        f"<div class=\"kpi-c\">{inline_md(k['caption'])}</div></div>" for k in kpis)
        visual.append(f"<div class=\"kpis\">{cards}</div>")
    for flow in flows_from_layout(s["layout"]):
        vertical = sum(len(c) for c in flow) > 60  # long boxes (an architecture chain) stack top to bottom
        arrow = f"<span class=\"arrow\">{'↓' if vertical else '→'}</span>"
        chips = arrow.join(f"<span class=\"chip\">{inline_md(c)}</span>" for c in flow)
        visual.append(f"<div class=\"flow{' vertical' if vertical else ''}\">{chips}</div>")
    for use in charts_for(s["layout"]):
        name = use["name"]
        stem = name[:-4]
        if use["background"]:
            bg_html = f"<img class=\"bg-chart\" alt=\"\" data-chart-ref=\"{stem}\">"
            refs.append(name)
            continue
        if name in placed:
            src_attr = f"data-chart-ref=\"{stem}\""
            refs.append(name)
        else:
            src_attr = f"id=\"chart-{stem}\" src=\"{chart_uri[name]}\""
            placed.add(name)
        visual.append(f"<figure class=\"chart\"><img {src_attr} alt=\"{stem}\">"
                      f"<figcaption><code>{name}</code></figcaption></figure>")
    if table is not None:
        visual.append(render_table(table, mark_unequal="不對等" in s["layout"]))
    bullets = "".join(f"<li>{inline_md(b)}</li>" for b in s["bullets"])
    body_cls = "body split" if visual else "body solo"
    vis_html = f"<div class=\"visual\">{''.join(visual)}</div>" if visual else ""
    notes = f"<p>{inline_md(s['notes'])}</p>"
    if s["qa"]:
        notes += "<h4>Q&amp;A防守備忘</h4><ul>" + "".join(f"<li>{inline_md(q)}</li>" for q in s["qa"]) + "</ul>"
    notes += f"<p class=\"layout-spec\">版面原規格：{inline_md(s['layout'])}</p>"
    html_s = (f"<section class=\"slide\" data-index=\"{s['num'] - 1}\" data-title=\"{html.escape(s['title'])}\">"
              f"{bg_html}<header><span class=\"tag\">{s['num']:02d}</span><h2>{inline_md(s['title'])}</h2></header>"
              f"<div class=\"conclusion\">{inline_md(s['conclusion'])}</div>"
              f"<div class=\"{body_cls}\"><div class=\"left\"><ul class=\"bullets\">{bullets}</ul>{left_extra}</div>"
              f"{vis_html}</div><footer class=\"foot\"><span>DS-MVTec · 單一seed · 部署內容皆為假說</span></footer>"
              f"<aside class=\"notes\">{notes}</aside></section>")
    return html_s, refs


CSS = r"""
:root{--bg:#070b10;--panel:#0e1621;--line:#1d2a3a;--fg:#e6edf5;--mute:#8da2b8;--acc:#3fd0e0;--acc2:#f2b33d;
--bad:#ff6b6b;--fs:1}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:#020407;color:var(--fg);overflow:hidden;
font-family:"Noto Sans TC","Microsoft JhengHei","PingFang TC","Segoe UI",system-ui,sans-serif}
#viewport{position:fixed;inset:0;display:flex;align-items:center;justify-content:center}
#stage{width:1600px;height:900px;position:relative;transform-origin:center center;flex:none}
.slide{position:absolute;inset:0;display:none;flex-direction:column;padding:44px 64px 40px;overflow:hidden;
background:radial-gradient(1200px 700px at 85% -10%,rgba(63,208,224,.10),transparent 60%),
repeating-linear-gradient(0deg,rgba(255,255,255,.025) 0 1px,transparent 1px 40px),
repeating-linear-gradient(90deg,rgba(255,255,255,.025) 0 1px,transparent 1px 40px),var(--bg);
border:1px solid var(--line);font-size:calc(22px*var(--fs))}
.slide.active{display:flex}
.bg-chart{position:absolute;right:40px;bottom:60px;width:820px;opacity:.08;filter:grayscale(.3);pointer-events:none}
header{display:flex;align-items:center;gap:20px;margin-bottom:14px;position:relative}
.tag{font:600 20px/1 "Consolas","Cascadia Mono",monospace;color:var(--bg);background:var(--acc);padding:8px 12px;
border-radius:6px}
h2{margin:0;font-size:calc(40px*var(--fs));font-weight:700;letter-spacing:.5px}
.conclusion{position:relative;border-left:6px solid var(--acc2);background:rgba(242,179,61,.08);padding:14px 20px;
font-size:calc(27px*var(--fs));font-weight:600;line-height:1.45;margin-bottom:18px;border-radius:0 8px 8px 0}
.body{flex:1;min-height:0;display:flex;gap:32px;position:relative}
.body.solo .left{max-width:1300px}
.body.solo .bullets{font-size:calc(26px*var(--fs))}
.body.split .left{flex:0 0 40%;min-width:0}
.bullets{margin:0;padding-left:1.1em;line-height:1.5}
.bullets li{margin:0 0 .55em}
.bullets li::marker{color:var(--acc)}
.visual{flex:1;min-width:0;display:flex;flex-direction:column;gap:14px;align-items:stretch}
.chart{margin:0;flex:1;min-height:0;display:flex;flex-direction:column;background:#f7f9fb;border-radius:10px;padding:8px}
.chart img{flex:1;min-height:0;width:100%;object-fit:contain}
.chart figcaption,.tbl figcaption{font-size:13px;color:#56697d;margin-top:4px;text-align:right}
.tbl figcaption{color:var(--mute)}
.tbl{margin:0;overflow:hidden}
table{border-collapse:collapse;width:100%;font-size:calc(17px*var(--fs));background:var(--panel);border-radius:8px;
overflow:hidden}
th{background:#13202e;color:var(--acc);font-weight:600;text-align:left}
th,td{padding:7px 10px;border-bottom:1px solid var(--line);vertical-align:top}
td.right,th.right{text-align:right;font-variant-numeric:tabular-nums}
td.right,td.nw{white-space:nowrap}
td.unequal{background:rgba(255,107,107,.13);color:#ffd2d2}
tbody tr:hover{background:rgba(63,208,224,.06)}
code{font-family:"Consolas","Cascadia Mono",monospace;font-size:.88em;color:#9fe7ef;background:rgba(63,208,224,.08);
padding:0 4px;border-radius:4px}
.kpis{display:flex;gap:18px}
.kpi{flex:1;background:var(--panel);border:1px solid var(--line);border-top:4px solid var(--acc);border-radius:10px;
padding:22px 20px}
.kpi-v{font:700 40px/1.1 "Consolas","Cascadia Mono",monospace;color:var(--acc);white-space:nowrap}
.kpi-c{margin-top:10px;color:var(--mute);font-size:19px;line-height:1.4}
.flow{display:flex;flex-wrap:wrap;align-items:center;gap:10px;background:var(--panel);border:1px solid var(--line);
border-radius:10px;padding:16px}
.chip{background:#13202e;border:1px solid #2a3d52;border-radius:8px;padding:10px 14px;font-size:calc(20px*var(--fs))}
.arrow{color:var(--acc2);font-size:26px}
.flow.vertical{flex-direction:column;align-items:flex-start;flex-wrap:nowrap}
.flow.vertical .arrow{padding-left:24px}
.foot{display:flex;justify-content:flex-start;color:var(--mute);font-size:15px;margin-top:10px;position:relative}
.notes{display:none}
.subtitle{position:relative;color:var(--mute);font-size:calc(16px*var(--fs));line-height:1.6;margin-top:18px;
border-top:1px dashed var(--line);padding-top:12px}
#progress{position:fixed;left:0;bottom:0;height:5px;background:var(--acc);width:0;transition:width .2s;z-index:30}
#counter{position:fixed;right:18px;bottom:12px;font:600 18px "Consolas",monospace;color:var(--fg);
background:rgba(14,22,33,.85);border:1px solid var(--line);padding:4px 10px;border-radius:6px;z-index:31}
#hint{position:fixed;left:18px;bottom:12px;font-size:13px;color:var(--mute);z-index:31}
#notes{position:fixed;left:0;right:0;bottom:0;height:0;overflow:auto;background:#0b121b;border-top:2px solid var(--acc2);
z-index:29;transition:height .2s;padding:0 28px;font-size:18px;line-height:1.7}
#notes.open{height:32vh;padding:16px 28px 40px}
#notes h3{margin:0 0 6px;color:var(--acc2);font-size:16px}
#notes h4{margin:10px 0 4px;color:var(--acc)}
#notes .layout-spec{color:var(--mute);font-size:14px;border-top:1px dashed var(--line);padding-top:8px}
#grid{position:fixed;inset:0;background:rgba(2,4,7,.96);z-index:40;display:none;overflow:auto;padding:36px}
#grid.open{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:18px;align-content:start}
.card{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px;cursor:pointer;
min-height:150px}
.card:hover,.card.current{border-color:var(--acc)}
.card b{font:700 22px "Consolas",monospace;color:var(--acc)}
.card h5{margin:6px 0;font-size:17px}
.card p{margin:0;color:var(--mute);font-size:14px;line-height:1.5}
.math sup{font-size:.7em}
"""

JS = r"""
(function(){
  var slides=[].slice.call(document.querySelectorAll('.slide'));
  var stage=document.getElementById('stage'), notes=document.getElementById('notes'),
      grid=document.getElementById('grid'), bar=document.getElementById('progress'),
      counter=document.getElementById('counter'), cur=0;
  [].slice.call(document.querySelectorAll('img[data-chart-ref]')).forEach(function(img){
    var src=document.getElementById('chart-'+img.getAttribute('data-chart-ref'));
    if(src){img.src=src.src;}
  });
  function pad(n){return (n<10?'0':'')+n;}
  function fit(){
    var h=window.innerHeight-(notes.classList.contains('open')?notes.offsetHeight:0);
    var s=Math.min(window.innerWidth/1600,h/900);
    stage.style.transform='scale('+s+')';
    stage.parentNode.style.bottom=(window.innerHeight-h)+'px';
  }
  function shrink(sl){
    var fs=1; sl.style.setProperty('--fs',fs);
    while(sl.scrollHeight>sl.clientHeight+1 && fs>0.62){fs-=0.04; sl.style.setProperty('--fs',fs.toFixed(2));}
  }
  function show(i){
    cur=Math.max(0,Math.min(slides.length-1,i));
    slides.forEach(function(s,j){s.classList.toggle('active',j===cur);});
    shrink(slides[cur]);
    counter.textContent=pad(cur+1)+' / '+pad(slides.length);
    bar.style.width=((cur+1)/slides.length*100)+'%';
    notes.innerHTML='<h3>講者備註 · '+pad(cur+1)+' '+slides[cur].getAttribute('data-title')+'</h3>'+
      slides[cur].querySelector('.notes').innerHTML;
    [].slice.call(grid.children).forEach(function(c,j){c.classList.toggle('current',j===cur);});
    if(location.hash!=='#'+(cur+1)){history.replaceState(null,'','#'+(cur+1));}
  }
  slides.forEach(function(s,j){
    var c=document.createElement('div'); c.className='card';
    c.innerHTML='<b>'+pad(j+1)+'</b><h5>'+s.querySelector('h2').innerHTML+'</h5><p>'+
      s.querySelector('.conclusion').innerHTML+'</p>';
    c.onclick=function(){grid.classList.remove('open'); show(j);};
    grid.appendChild(c);
  });
  document.addEventListener('keydown',function(e){
    var k=e.key;
    if(k==='ArrowRight'||k===' '||k==='PageDown'){e.preventDefault();show(cur+1);}
    else if(k==='ArrowLeft'||k==='PageUp'){e.preventDefault();show(cur-1);}
    else if(k==='Home'){e.preventDefault();show(0);}
    else if(k==='End'){e.preventDefault();show(slides.length-1);}
    else if(k==='n'||k==='N'){notes.classList.toggle('open');setTimeout(fit,220);}
    else if(k==='g'||k==='G'){grid.classList.toggle('open');}
    else if(k==='Escape'){grid.classList.remove('open');}
    else if(k==='f'||k==='F'){
      if(!document.fullscreenElement){document.documentElement.requestFullscreen&&document.documentElement.requestFullscreen();}
      else{document.exitFullscreen&&document.exitFullscreen();}
    }
  });
  window.addEventListener('resize',fit);
  var start=parseInt((location.hash||'#1').slice(1),10);
  fit(); show(isNaN(start)?0:start-1);
})();
"""


def build_html(deck: dict, chart_bytes: dict, paper_text: str, latency_text: str) -> tuple[str, dict]:
    chart_uri = {n: "data:image/png;base64," + base64.b64encode(b).decode("ascii") for n, b in chart_bytes.items()}
    slides = deck["slides"]
    placed: set[str] = set()
    parts, report = [], {"tables": {}, "chart_refs": [], "flows": {}, "kpis": {}}
    for s in slides:
        table = None
        if s["num"] in SLIDE_TABLES:
            src, tid, keep = SLIDE_TABLES[s["num"]]
            table = load_table(src, tid, keep, paper_text, latency_text)
            report["tables"][s["num"]] = {"origin": table["origin"], "rows": len(table["rows"]),
                                         "cols": len(table["header"])}
        extra = f"<p class=\"subtitle\">{inline_md(deck['subtitle'])}</p>" if s["num"] == 1 and deck["subtitle"] else ""
        sh, refs = render_slide(s, chart_uri, placed, table, extra)
        report["chart_refs"] += [(s["num"], r) for r in refs]
        flows = flows_from_layout(s["layout"])
        if flows:
            report["flows"][s["num"]] = [len(f) for f in flows]
        kp = kpis_from_layout(s["layout"], s["bullets"])
        if kp:
            report["kpis"][s["num"]] = [k["value"] for k in kp]
        parts.append(sh)
    missing = set(CHART_FILES) - placed
    assert not missing, f"charts never shown in the foreground of any slide: {sorted(missing)}"
    doc = ("<!DOCTYPE html>\n<html lang=\"zh-Hant\">\n<head>\n<meta charset=\"utf-8\">\n"
           "<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n"
           f"<title>{html.escape(deck['title'])}</title>\n<style>{CSS}</style>\n</head>\n<body>\n"
           f"<div id=\"viewport\"><div id=\"stage\">\n" + "\n".join(parts) + "\n</div></div>\n"
           "<div id=\"notes\"></div><div id=\"grid\"></div><div id=\"progress\"></div>"
           "<div id=\"counter\"></div><div id=\"hint\">←/→換頁 · N備註 · G總覽 · F全螢幕</div>\n"
           f"<script>{JS}</script>\n</body>\n</html>\n")
    return doc, report


def verify_html(doc: str, chart_bytes: dict) -> dict:
    n_slides = len(re.findall(r"<section class=\"slide\"", doc))
    uris = re.findall(r"data:image/png;base64,([A-Za-z0-9+/=]+)", doc)
    embedded = {sha256_bytes(base64.b64decode(u)) for u in uris}
    expected = {n: sha256_bytes(b) for n, b in chart_bytes.items()}
    external = sorted(set(EXTERNAL_RE.findall(doc)))
    res = {"slides": n_slides, "data_uris": len(uris),
           "charts_matched": sorted(n for n, h in expected.items() if h in embedded),
           "external_url_hits": external, "bytes": len(doc.encode("utf-8"))}
    assert n_slides == EXPECTED_SLIDES, f"expected {EXPECTED_SLIDES} slides, got {n_slides}"
    assert len(uris) == len(CHART_FILES), f"expected {len(CHART_FILES)} embedded charts, got {len(uris)}"
    assert res["charts_matched"] == sorted(CHART_FILES), f"embedded PNGs do not match files: {res}"
    assert not external, f"external references found: {external}"
    return res


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Build the self-contained offline HTML deck.")
    ap.add_argument("--deck-md", default=str(REPO_ROOT / ".staging/wave11_paper_v2/tsmc_executive_deck_zh.md"))
    ap.add_argument("--paper-md", default=str(REPO_ROOT / ".staging/wave11_paper_v2/technical_paper_v2_en.md"))
    ap.add_argument("--charts-dir", default=str(REPO_ROOT / "results/all_21_runs_comparison"))
    ap.add_argument("--latency-md", default=str(REPO_ROOT / "results/all_21_runs_comparison/latency_profile.md"))
    ap.add_argument("--out", default=str(here / "tsmc_deck_offline.html"))
    args = ap.parse_args(argv)

    inputs = {"deck_md": Path(args.deck_md), "paper_md": Path(args.paper_md), "latency_md": Path(args.latency_md)}
    raw = {k: p.read_bytes() for k, p in inputs.items()}
    chart_paths = {n: Path(args.charts_dir) / n for n in CHART_FILES}
    chart_bytes = {n: p.read_bytes() for n, p in chart_paths.items()}

    deck = parse_deck(raw["deck_md"].decode("utf-8"))
    nums = [s["num"] for s in deck["slides"]]
    assert nums == list(range(1, EXPECTED_SLIDES + 1)), f"slide numbers {nums} != 1..{EXPECTED_SLIDES}"

    doc, report = build_html(deck, chart_bytes, raw["paper_md"].decode("utf-8"), raw["latency_md"].decode("utf-8"))
    check = verify_html(doc, chart_bytes)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8", newline="\n")

    build = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "git_commit": git_commit(),
             "inputs": {k: {"path": p.resolve().relative_to(REPO_ROOT).as_posix(), "sha256": sha256_bytes(raw[k])}
                        for k, p in inputs.items()},
             "charts": {n: {"path": p.resolve().relative_to(REPO_ROOT).as_posix(),
                            "sha256": sha256_bytes(chart_bytes[n]), "bytes": len(chart_bytes[n])}
                        for n, p in chart_paths.items()},
             "expected": {"slides": EXPECTED_SLIDES, "charts": len(CHART_FILES), "external_urls": 0},
             "actual": {"slides": check["slides"], "charts": len(check["charts_matched"]),
                        "external_urls": len(check["external_url_hits"])},
             "output": {"path": out.resolve().relative_to(REPO_ROOT).as_posix(), "bytes": check["bytes"],
                        "sha256": sha256_bytes(doc.encode("utf-8"))},
             "slide_tables": {str(k): v for k, v in report["tables"].items()},
             "chart_reuse": [{"slide": s, "chart": c} for s, c in report["chart_refs"]],
             "flows": {str(k): v for k, v in report["flows"].items()},
             "kpis": {str(k): v for k, v in report["kpis"].items()}}
    out.with_suffix(".build.json").write_text(json.dumps(build, ensure_ascii=False, indent=2) + "\n",
                                              encoding="utf-8", newline="\n")
    print(json.dumps({"out": build["output"], "actual": build["actual"], "charts_matched": check["charts_matched"],
                      "tables": build["slide_tables"], "flows": build["flows"], "kpis": build["kpis"]},
                     ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
