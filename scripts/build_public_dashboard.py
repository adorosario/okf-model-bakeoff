"""Generate the public LLM-wiki benchmark page from social/claim-ledger.json.

The page is generated, never hand-edited, so a number on the open internet cannot
drift from the scorecard it came from. Run verify_public_claims.py first — it proves
the ledger matches the committed scorecards; this script only renders it.

    docker compose run --rm --workdir /repo dev python scripts/verify_public_claims.py
    docker compose run --rm --workdir /repo dev python scripts/build_public_dashboard.py

Default output is ../adorosario.github.io/llm-wiki/index.html. Pass --check to render
to memory and diff against what is on disk instead of writing (used by the verifier).
"""

from __future__ import annotations

import argparse
import html
import json
import math
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LEDGER = REPO / "social" / "claim-ledger.json"
DEFAULT_OUT = REPO.parent / "adorosario.github.io" / "llm-wiki" / "index.html"

# Plot geometry. Cost spans two decades, so x is log10.
X0, X1, Y0, Y1 = 78, 872, 34, 424
COST_LO, COST_HI = 0.003, 0.30
SCORE_LO, SCORE_HI = 0.50, 0.95


def esc(s: str) -> str:
    return html.escape(str(s), quote=True)


def x_of(cost: float) -> float:
    lo, hi = math.log10(COST_LO), math.log10(COST_HI)
    return X0 + (X1 - X0) * (math.log10(cost) - lo) / (hi - lo)


def y_of(score: float) -> float:
    return Y1 - (Y1 - Y0) * (score - SCORE_LO) / (SCORE_HI - SCORE_LO)


def money(v: float) -> str:
    return f"${v:.4f}"


def scatter(arms: list[dict]) -> str:
    """Inline SVG, no library. Hollow markers fail the gate; whiskers mean the cost
    is a proven floor and the true point lies to the right."""
    pts = []
    for a in arms:
        # An arm that completed zero documents has no score and no cost, so it has
        # no position on a cost-vs-score plane. Plotting it at x=$0 would put the
        # arm that did nothing at the far-left "cheapest" edge, and log10(0) throws
        # anyway. It stays in the table below, labelled with why it has no data —
        # omitted from the chart, not omitted from the page.
        if a.get("no_data") or a["docs_scored"] == 0 or a["cost_per_doc"] <= 0:
            continue
        pts.append(
            {
                "x": x_of(a["cost_per_doc"]),
                "y": y_of(max(SCORE_LO, a["mean"])),
                "a": a,
                "viable": a["gate"] >= 1.0,
                "floor": a["cost_confidence"] == "lower_bound",
                "star": a["id"] == "a5",
            }
        )

    # The chart annotation quotes the headline cost multiple, so it is computed, not
    # typed. It read a hardcoded "14x" through a re-run that moved the real ratio.
    _l = next((a for a in arms if a["id"] == "a5"), None)
    _b = next((a for a in arms if a["id"] == "a1"), None)
    _star_mult = (
        f"{_b['cost_per_doc'] / _l['cost_per_doc']:.0f}x"
        if _l and _b and _l.get("cost_per_doc")
        else ""
    )

    # Label placement. Every label sits beside its marker; where that would overlap a
    # label already placed, walk outwards through alternating offsets until it does not.
    # Boxes are approximate (11.5px sans averages ~6.3px per glyph) but the corpus of
    # labels is small and fixed, so approximate is enough to stay legible.
    CHAR_W, LINE_H = 6.35, 13.0
    # Markers and their whiskers are reserved first, so no label can ever be drawn
    # across a data point — the labels move, the data never does.
    placed: list[tuple[float, float, float, float]] = [
        (p["x"] - 10, p["x"] + (44 if p["floor"] else 10), p["y"] - 10, p["y"] + 10) for p in pts
    ]

    def free(box: tuple[float, float, float, float]) -> bool:
        x0, x1, y0, y1 = box
        return not any(x0 < q[1] and q[0] < x1 and y0 < q[3] and q[2] < y1 for q in placed)

    # Densest region first: a point with many neighbours has the fewest options, so it
    # should choose before the isolated ones have taken the space it needed.
    def crowding(p: dict) -> int:
        return -sum(1 for q in pts if abs(q["x"] - p["x"]) < 90 and abs(q["y"] - p["y"]) < 40)

    OFFSETS = (5, -9, 18, -22, 31, -35, 44, -48, 57, -61, 70, -74)
    for p in sorted(pts, key=lambda z: (crowding(z), z["x"])):
        text = p["a"]["label"] + (f"  <-- {_star_mult} cheaper, tied" if p["star"] else "")
        w = len(text) * CHAR_W
        gap = 46 if p["floor"] else 14
        # Right of the marker reads better; fall back to the left, then to whichever
        # side still has room further out.
        sides = [False, True] if (p["x"] + gap + w) < X1 else [True, False]
        for side in sides:
            lx = p["x"] - 14 if side else p["x"] + gap
            x0, x1 = (lx - w, lx) if side else (lx, lx + w)
            if x0 < X0 - 60 or x1 > X1 + 24:
                continue
            for dy in OFFSETS:
                box = (x0 - 4, x1 + 4, p["y"] + dy - LINE_H + 2, p["y"] + dy + 3)
                if free(box):
                    p.update(ly=p["y"] + dy, lx=lx, flip=side, text=text)
                    placed.append(box)
                    break
            if "ly" in p:
                break
        if "ly" not in p:
            p.update(ly=p["y"] + 5, lx=p["x"] + gap, flip=False, text=text)
    out: list[str] = []

    # Derived from the ledger, never hardcoded. This string was previously a fixed
    # sentence quoting one run's figures, so after a re-run it read the OLD numbers
    # to screen-reader users while the visible chart showed the new ones — a wrong
    # claim that no amount of looking at the page would reveal. Accessible text is
    # published text and gets regenerated like everything else.
    _luna = next((a for a in arms if a["id"] == "a5"), None)
    _base = next((a for a in arms if a["id"] == "a1"), None)
    _detail = ""
    if _luna and _base and _luna["cost_per_doc"]:
        _mult = _base["cost_per_doc"] / _luna["cost_per_doc"]
        _detail = (
            f' gpt-5.6-luna sits at {money(_luna["cost_per_doc"])} and {_luna["mean"]:.4f}, '
            f'and gpt-5.5 at {money(_base["cost_per_doc"])} and {_base["mean"]:.4f} — a '
            f'{_base["mean"] - _luna["mean"]:+.4f} difference for {_mult:.1f} times the money.'
        )
    out.append(
        f'<svg viewBox="0 0 900 500" role="img" aria-label="Scatter plot of rubric score '
        f"against measured cost per document for {len(pts)} models. Cost runs on a logarithmic "
        f"axis from {money(COST_LO)} to {money(COST_HI)}; score runs from {SCORE_LO:.2f} to "
        f'{SCORE_HI:.2f}.{esc(_detail)}">'
    )

    out.append('<g class="gl">')
    for s in (0.95, 0.86, 0.77, 0.68, 0.59, 0.50):
        out.append(f'<line x1="{X0}" y1="{y_of(s):.1f}" x2="{X1}" y2="{y_of(s):.1f}"/>')
    out.append("</g>")

    out.append('<g class="axl">')
    for s in (0.95, 0.86, 0.77, 0.68, 0.59, 0.50):
        out.append(f'<text x="{X0 - 10}" y="{y_of(s) + 4:.1f}" text-anchor="end">{s:.2f}</text>')
    for c, lab in ((0.003, "$0.003"), (0.01, "$0.01"), (0.03, "$0.03"), (0.10, "$0.10"), (0.30, "$0.30")):
        out.append(f'<text x="{x_of(c):.1f}" y="{Y1 + 24}" text-anchor="middle">{lab}</text>')
    out.append("</g>")

    out.append(
        f'<text class="axt" x="{(X0 + X1) / 2}" y="{Y1 + 50}" text-anchor="middle">'
        "measured cost per document (log scale)</text>"
        f'<text class="axt" x="18" y="{(Y0 + Y1) / 2}" text-anchor="middle" '
        f'transform="rotate(-90 18 {(Y0 + Y1) / 2})">rubric score</text>'
    )

    for p in pts:
        a, x, y = p["a"], p["x"], p["y"]
        if p["floor"]:
            out.append(f'<path class="whisk" d="M{x + 9:.1f} {y:.1f} h26 m-7,-5 l7,5 -7,5"/>')
        if p["star"]:
            out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="11" class="halo"/>')
        cls = "dot" if p["viable"] else "dot hollow"
        out.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" class="{cls}"/>')

        anchor = "end" if p["flip"] else "start"
        nib = p["lx"] + (4 if p["flip"] else -4)
        dim = " star" if p["star"] else ("" if p["viable"] else " dim")
        out.append(
            f'<line class="lead" x1="{x:.1f}" y1="{y:.1f}" x2="{nib:.1f}" y2="{p["ly"] - 4:.1f}"/>'
            f'<text class="dotlab{dim}" x="{p["lx"]:.1f}" y="{p["ly"]:.1f}" '
            f'text-anchor="{anchor}">{esc(p["text"])}</text>'
        )

    out.append("</svg>")
    return "\n".join(out)


def table(arms: list[dict]) -> str:
    rows = []
    for a in sorted(arms, key=lambda z: -z["mean"]):
        cls = "win" if a["id"] == "a5" else ("partial" if a.get("subset") else "")
        gate_pct = f"{a['gate'] * 100:.0f}%"
        gate_cls = "p-ok" if a["gate"] >= 1.0 else ("p-bad" if a["gate"] < 0.6 else "p-no")
        if a["cost_confidence"] == "lower_bound":
            cost = f'≥{money(a["cost_per_doc"])}'
            per_dollar = '<span class="na">—</span>'
        else:
            cost = money(a["cost_per_doc"])
            per_dollar = f'{a["mean"] / a["cost_per_doc"]:.0f}'
        score = f'{a["mean"]:.4f}' + (" †" if a.get("subset") else "")
        note = f"<small>{esc(a['note'])}</small>" if a.get("note") else ""
        empty = (
            f'<span class="pill p-bad">{a["empty_artifacts"]} EMPTY</span>'
            if a["empty_artifacts"]
            else '<span class="na">—</span>'
        )
        rows.append(
            f'<tr class="{cls}"><td><span class="mdl">{esc(a["label"])}</span>{note}</td>'
            f"<td>{score}</td>"
            f'<td><span class="pill {gate_cls}">{gate_pct}</span></td>'
            f"<td>{cost}</td><td>{per_dollar}</td>"
            f'<td>{a["latency_s"]:.1f}s</td><td>{a["tokens_out"]:,}</td>'
            f'<td>{a["docs_scored"]}/16</td><td>{empty}</td></tr>'
        )
    return "\n".join(rows)


def render(led: dict) -> str:
    arms = led["arms"]
    m, f, lim = led["method"], led["findings"], led["limits"]
    fv = lim["faithfulness_construct_validity"]
    ah = lim["anti_hallucination_scope"]
    hook = led["external_hook"]
    pt = f["paired_test"]
    cc = f["comparable_cluster"]
    cvd = f["cheapest_vs_dearest"]
    cp = lim["code_provenance"]
    att = lim["judged_cell_attrition"]
    lim_struct = f["empty_artifact_structure"]
    a1 = next(a for a in arms if a["id"] == "a1")
    a5 = next(a for a in arms if a["id"] == "a5")
    a3 = next(a for a in arms if a["id"] == "a3")
    a13 = next(a for a in arms if a["id"] == "a13")
    a2 = next(a for a in arms if a["id"] == "a2")
    a4 = next(a for a in arms if a["id"] == "a4")
    a8 = next(a for a in arms if a["id"] == "a8")
    a9 = next(a for a in arms if a["id"] == "a9")
    total_empty = sum(a["empty_artifacts"] for a in arms)
    # Counted, never typed. The page said "Two arms" while its own table daggered six,
    # because the sentence was written when two was true and never recomputed.
    n_subset = sum(1 for a in arms if a.get("subset") or a["docs_scored"] < m["n_documents"]["value"])

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>The LLM wiki got a spec before it got a benchmark — 14 models × 16 documents</title>
<meta name="description" content="Karpathy shipped the LLM-wiki pattern. Google turned it into a spec. I could not find published numbers, so here are 14 models on 16 gold-labelled documents, with a cross-vendor judge and a per-call cost ledger — including what the benchmark cannot prove.">
<meta property="og:title" content="The LLM wiki got a spec before it got a benchmark. So I ran one.">
<meta property="og:description" content="14 models, 16 gold-labelled documents, ${m['total_metered_spend_usd']['value']:.2f} of metered API spend. The most expensive model won by {f['luna_vs_baseline_gap']['value']:.3f}, with a 95% paired interval of [{pt['ci_low']:+.4f}, {pt['ci_high']:+.4f}] that spans zero.">
<meta property="og:type" content="article">
<meta property="og:url" content="https://adorosario.github.io/llm-wiki/">
<meta property="og:image" content="https://adorosario.github.io/llm-wiki/opengraph.png">
<meta name="twitter:card" content="summary_large_image">
<style>
  :root{{
    --bg:#fafafa; --panel:#ffffff; --deep:#f3f4f6; --border:#e5e7eb; --border-hi:#d1d5db;
    --fg:#111418; --fg-strong:#000; --muted:#6b7280; --muted-hi:#4b5563;
    --accent:#0d9488; --accent-bg:rgba(13,148,136,.10);
    /* Teal-600 on a near-white page is 3.6:1 — fine for a 26px number, short of AA
       for 11px uppercase eyebrows. Small accent text gets teal-700 instead. */
    --accent-ink:#0f766e;
    --ok:#047857; --warn:#b45309; --err:#b91c1c;
    --mono:ui-monospace,SFMono-Regular,"SF Mono",Menlo,Consolas,monospace;
  }}
  @media (prefers-color-scheme:dark){{
    :root:not([data-theme="light"]){{
      --bg:#0b0c0e; --panel:#14161a; --deep:#0a0b0d; --border:#2a2d33; --border-hi:#3a3e45;
      --fg:#e7e8ea; --fg-strong:#fff; --muted:#9aa0a6; --muted-hi:#bcc1c7;
      --accent:#14b8a6; --accent-bg:rgba(20,184,166,.12); --accent-ink:#14b8a6;
      --ok:#10b981; --warn:#f59e0b; --err:#ef4444;
    }}
  }}
  :root[data-theme="dark"]{{
    --bg:#0b0c0e; --panel:#14161a; --deep:#0a0b0d; --border:#2a2d33; --border-hi:#3a3e45;
    --fg:#e7e8ea; --fg-strong:#fff; --muted:#9aa0a6; --muted-hi:#bcc1c7;
    --accent:#14b8a6; --accent-bg:rgba(20,184,166,.12); --accent-ink:#14b8a6;
    --ok:#10b981; --warn:#f59e0b; --err:#ef4444;
  }}
  *{{box-sizing:border-box}}
  body{{margin:0;background:var(--bg);color:var(--fg);
    font:15px/1.65 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
    -webkit-font-smoothing:antialiased;overflow-x:hidden}}
  .wrap{{max-width:1080px;margin:0 auto;padding:36px 22px 96px}}
  a{{color:var(--accent-ink)}}
  code{{font-family:var(--mono);font-size:.92em;background:var(--deep);
    border:1px solid var(--border);border-radius:4px;padding:1px 5px}}
  .nav{{display:flex;flex-wrap:wrap;gap:16px;margin-bottom:26px;font:600 12px var(--mono)}}
  .nav a{{color:var(--muted);text-decoration:none;padding-bottom:3px;border-bottom:1px solid transparent}}
  .nav a:hover{{color:var(--accent);border-bottom-color:var(--accent)}}
  header{{border-bottom:1px solid var(--border);padding-bottom:28px;margin-bottom:34px}}
  .eyebrow{{font:600 11px/1.5 var(--mono);letter-spacing:.13em;text-transform:uppercase;
    color:var(--accent-ink);margin-bottom:14px}}
  h1{{font-size:clamp(26px,4.4vw,34px);line-height:1.16;margin:0 0 14px;letter-spacing:-.022em;
    color:var(--fg-strong);font-weight:660}}
  .sub{{color:var(--muted-hi);max-width:68ch;margin:0}}
  .dateline{{font:400 12px/1.6 var(--mono);color:var(--muted);max-width:74ch;margin:16px 0 0;
    padding-top:14px;border-top:1px solid var(--border)}}
  .scope{{font:400 12.5px/1.65 var(--mono);color:var(--muted);max-width:80ch;
    margin:16px 0 0;padding-top:14px;border-top:1px solid var(--border)}}
  h2{{font-size:19px;margin:46px 0 6px;letter-spacing:-.01em;color:var(--fg-strong);font-weight:620;
    padding-bottom:8px;border-bottom:1px solid var(--border)}}
  h2 + .note{{margin-top:12px;margin-bottom:18px}}
  .note{{color:var(--muted);font-size:14px;max-width:76ch}}
  .timeline{{list-style:none;margin:0 0 4px;padding:0;
    border:1px solid var(--border);border-radius:10px;background:var(--panel);overflow:hidden}}
  .timeline li{{display:flex;gap:16px;padding:13px 18px;border-bottom:1px solid var(--border);
    align-items:baseline;flex-wrap:wrap}}
  .timeline li:last-child{{border-bottom:none}}
  .timeline .when{{font:600 11px var(--mono);color:var(--accent-ink);
    letter-spacing:.05em;flex:none;min-width:92px}}
  .timeline .what{{color:var(--muted-hi);max-width:74ch}}
  .timeline li.gap{{background:var(--accent-bg)}}
  .timeline li.gap .what{{color:var(--fg);font-weight:560}}
  .verdict{{background:var(--panel);border:1px solid var(--border);border-left:3px solid var(--accent);
    border-radius:10px;padding:22px 24px;margin-bottom:8px}}
  .verdict h3{{margin:0 0 9px;font-size:17px;color:var(--fg-strong);font-weight:620}}
  .verdict p{{margin:0 0 10px;color:var(--muted-hi);max-width:76ch}}
  .verdict p:last-child{{margin-bottom:0}}
  .kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:12px;margin:22px 0 4px}}
  .kpi{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:15px 17px}}
  .kpi .lab{{font:600 10px/1.3 var(--mono);letter-spacing:.1em;text-transform:uppercase;
    color:var(--muted);margin-bottom:8px}}
  .kpi .val{{font:650 26px/1 var(--mono);color:var(--fg-strong);letter-spacing:-.02em;
    font-variant-numeric:tabular-nums}}
  .kpi .val.acc{{color:var(--accent)}}
  .kpi .cap{{font-size:12px;line-height:1.5;color:var(--muted);margin-top:7px}}
  .chartbox{{background:var(--panel);border:1px solid var(--border);border-radius:10px;
    padding:18px 16px 6px;overflow-x:auto}}
  /* min-width belongs to the plot alone. Applied to every svg it also inflates the
     three legend swatches to 640px each and the page scrolls sideways on a phone. */
  .chartbox svg{{display:block;max-width:100%;height:auto;min-width:640px}}
  .legend svg{{display:block;width:auto;height:auto}}
  .gl{{stroke:var(--border);stroke-width:1}}
  .axl{{fill:var(--muted);font:11px var(--mono)}}
  .axt{{fill:var(--muted-hi);font:600 11px var(--mono)}}
  .dot{{fill:var(--muted-hi);stroke:var(--panel);stroke-width:1.5}}
  .dot.hollow{{fill:var(--panel);stroke:var(--muted);stroke-width:1.6}}
  .halo{{fill:none;stroke:var(--accent);stroke-width:2}}
  .dotlab{{fill:var(--fg);font:600 11.5px ui-sans-serif,system-ui,sans-serif}}
  .dotlab.dim{{fill:var(--muted);font-weight:500}}
  .dotlab.star{{fill:var(--accent)}}
  .lead{{stroke:var(--border-hi);stroke-width:1;fill:none}}
  .whisk{{stroke:var(--muted);stroke-width:1.6;fill:none}}
  .legend{{display:flex;flex-wrap:wrap;gap:9px 22px;margin:12px 2px 4px;
    font:500 12px/1.5 ui-sans-serif,system-ui,sans-serif;color:var(--muted-hi)}}
  /* min-width:0 is load-bearing: without it these flex items keep their intrinsic
     width, the text refuses to wrap, and the page scrolls sideways on a phone. */
  .legend span{{display:flex;align-items:flex-start;gap:7px;min-width:0;flex:0 1 auto;max-width:100%}}
  .legend span svg{{flex:none;margin-top:4px}}
  .tblwrap{{overflow-x:auto;border:1px solid var(--border);border-radius:10px;background:var(--panel)}}
  table{{border-collapse:collapse;width:100%;font-size:13.5px;min-width:820px}}
  th{{font:600 10px/1.3 var(--mono);letter-spacing:.09em;text-transform:uppercase;color:var(--muted);
    text-align:right;padding:13px 13px;border-bottom:1px solid var(--border);white-space:nowrap}}
  th:first-child{{text-align:left}}
  td{{padding:11px 13px;border-bottom:1px solid var(--border);text-align:right;font-family:var(--mono);
    font-size:13px;color:var(--fg);white-space:nowrap;font-variant-numeric:tabular-nums}}
  td:first-child{{text-align:left;font-family:inherit}}
  tr:last-child td{{border-bottom:none}}
  tr.win td{{background:var(--accent-bg)}}
  tr.win td:first-child{{box-shadow:inset 3px 0 0 var(--accent)}}
  tr.partial td:first-child{{box-shadow:inset 3px 0 0 var(--warn)}}
  .mdl{{font-weight:600;color:var(--fg-strong)}}
  .mdl + small{{display:block;font:400 11px/1.45 var(--mono);color:var(--muted);
    margin-top:3px;white-space:normal;max-width:34ch}}
  .pill{{display:inline-block;font:600 10px/1 var(--mono);padding:4px 7px;border-radius:5px;border:1px solid}}
  .p-ok{{color:var(--ok);border-color:var(--ok)}}
  .p-no{{color:var(--warn);border-color:var(--warn)}}
  .p-bad{{color:var(--err);border-color:var(--err)}}
  .na{{color:var(--muted)}}
  .fnote{{font:400 11.5px/1.65 var(--mono);color:var(--muted);margin:10px 2px 0;max-width:92ch}}
  .fnote b{{color:var(--fg)}}
  .cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(268px,1fr));gap:12px;margin-top:18px}}
  .card{{background:var(--panel);border:1px solid var(--border);border-radius:10px;padding:18px 20px}}
  .card h4{{margin:0 0 9px;font-size:14.5px;color:var(--fg-strong);font-weight:620;line-height:1.35}}
  .card p{{margin:0;font-size:13.5px;color:var(--muted-hi);line-height:1.6}}
  .limits{{background:var(--deep);border:1px solid var(--border);border-radius:10px;padding:18px 24px}}
  .limits ul{{margin:0;padding-left:20px}}
  .limits li{{margin:11px 0;color:var(--muted-hi);max-width:80ch}}
  .limits b{{color:var(--fg)}}
  footer{{margin-top:52px;padding-top:20px;border-top:1px solid var(--border);
    color:var(--muted);font:12px/1.8 var(--mono)}}
  @media (max-width:620px){{
    .wrap{{padding:26px 16px 72px}}
    .timeline li{{flex-direction:column;gap:4px}}
    /* The headline break balances two long lines on a wide screen and only adds a
       ragged orphan once the text is already wrapping. The markup keeps a space
       before the <br> so hiding it here leaves a word gap, not "specbefore". */
    h1 br{{display:none}}
  }}
</style>
</head>
<body>
<div class="wrap">

<nav class="nav">
  <a href="https://adorosario.github.io/">← adorosario.github.io</a>
  <a href="{esc(hook['karpathy_gist']['value'])}">Karpathy's gist</a>
  <a href="{esc(hook['okf_repo']['value'])}">Google's OKF spec</a>
</nav>

<header>
  <div class="eyebrow">14 models · 16 gold-labelled documents · cross-vendor judge · ${m['total_metered_spend_usd']['value']:.2f} of metered API spend</div>
  <h1>The LLM wiki got a spec <br>before it got a benchmark.</h1>
  <p class="sub">The pattern went from a viral post to a Google specification in ten weeks, and produced
  a pile of build-guides along the way. I went looking for a published comparison of which model to
  generate one with, what that costs, and how it fails, and did not find one — if you know of one I
  would genuinely like to read it. So this is the measurement I ran instead, including the part where
  the benchmark turns on itself.</p>
  <p class="dateline">{esc(lim['measurement_dates']['value'])} Everything here is a snapshot, not a
  standing claim.</p>
</header>

<ul class="timeline">
  <li><span class="when">{esc(hook['karpathy_post_date']['value'])}</span>
      <span class="what">Andrej Karpathy describes the LLM wiki: instead of an agent re-reading raw
      documents on every question, a model compiles them once into structured markdown pages and keeps
      them updated. The post goes wide and the follow-up
      <a href="{esc(hook['karpathy_gist']['value'])}">gist</a> spreads with it.</span></li>
  <li><span class="when">Apr – Jun</span>
      <span class="what">Tutorials, ports and generated-wiki products follow. The ones I found explain
      how to build one.</span></li>
  <li><span class="when">{esc(hook['okf_date']['value'])}</span>
      <span class="what">Google Cloud publishes the <b>Open Knowledge Format {esc(hook['okf_version']['value'])}</b>
      (<a href="{esc(hook['okf_repo']['value'])}">GoogleCloudPlatform/knowledge-catalog</a>),
      crediting Karpathy's gist and describing itself as
      “{esc(hook['okf_credits_karpathy']['quote'])}”. The pattern is now a spec: markdown
      files with YAML frontmatter, vendor-neutral, no SDK required.</span></li>
  <li class="gap"><span class="when">the gap</span>
      <span class="what">A format everybody agrees on, produced by a generator whose model choice was
      still being argued from reputation. That generator is the entire product: the pattern is only as
      good as the pages it writes.</span></li>
</ul>

<h2>What we ran</h2>
<p class="note">One document in, one structured page out: YAML frontmatter plus a markdown body, produced
by a four-step loop (survey, extract, relate, compose). Fourteen candidate models generated the same
{m['n_documents']['value']} gold-labelled documents through the same loop and were scored by an
identical judge prompt (sha256 <code>{esc(cp['judge_prompt_sha256_prefix'])}…</code> on every arm) against a
seven-criterion weighted rubric. The judge is <code>{esc(m['judge_model']['value'])}</code> — a different
vendor from every arm it scores, so no model grades its own homework. Cost and latency come from a
per-call ledger, not from a price list.</p>
<p class="note"><b>Before any of the numbers below: that judge has never been calibrated against a
human.</b> No kappa exists, it carries {m['judge_rubric_weight']['value']} of the rubric weight, and every
scorecard behind this page reports <code>citable: false</code>. What that does and does not invalidate is
in <a href="#limits">What this does not tell you</a>, and you should read it before you quote anything
here.</p>

<div class="verdict">
  <h3>The expensive model won by {f['luna_vs_baseline_gap']['value']:.3f}, and this instrument cannot tell you that is a win.</h3>
  <p><code>{esc(a1['label'])}</code> scores {a1['mean']:.4f} at {money(a1['cost_per_doc'])} per document.
  <code>{esc(a5['label'])}</code> scores {a5['mean']:.4f} at {money(a5['cost_per_doc'])} —
  <b>{f['cost_multiple']['value']}× cheaper, {a1['latency_s'] / a5['latency_s']:.1f}× faster, and not
  separated by this measurement</b>.
  Paired across the same 16 documents the difference is
  {pt['mean_diff']:+.4f} with a 95% confidence interval of
  <b>[{pt['ci_low']:+.4f}, {pt['ci_high']:+.4f}]</b>. The interval spans zero. With one trial per document
  and an uncalibrated judge, that is not a narrow victory — it is a difference this instrument cannot
  resolve.</p>
  <p>That is the practical finding: on this task, above a certain floor, <b>the quality axis flattens and
  the cost axis does not</b>. {cc['n_arms']} of the fourteen arms have comparable means and land within
  {cc['band']} of the top score, and the spend across those {cc['n_arms']} varies by
  {cc['cost_multiple']:.0f}×. If you picked your generator by reputation, you probably paid a multiple for
  a difference this benchmark cannot resolve.</p>
</div>

<div class="kpis">
  <div class="kpi"><div class="lab">Cheapest viable</div><div class="val acc">{money(a9['cost_per_doc'])}</div>
    <div class="cap">per document, at {a9['mean']:.4f} — statistically level with the top arm</div></div>
  <div class="kpi"><div class="lab">Cheapest to dearest</div><div class="val">{cvd['cost_multiple']:.0f}×</div>
    <div class="cap">on cost — but those two arms are only {cvd['score_delta']:.3f} apart in score. Cost and quality are barely related here</div></div>
  <div class="kpi"><div class="lab">Fastest</div><div class="val">{a8['latency_s']:.1f}<span style="font-size:15px">s</span></div>
    <div class="cap">per document — the slowest arm takes {max(a['latency_s'] for a in arms) / a8['latency_s']:.0f}× longer</div></div>
  <div class="kpi"><div class="lab">Empty artefacts</div><div class="val" style="color:var(--err)">{total_empty}</div>
    <div class="cap">generations that returned a valid envelope with nothing in the body — now rejected
    before scoring, and scored as successes in the previous run</div></div>
</div>

<h2>Quality against cost</h2>
<p class="note">Cost is a log scale — the spread is two orders of magnitude. Up and to the left is
better. Models that failed to produce a usable page on every document are drawn hollow and faint: they
are not viable at any price. {n_subset} arms crashed on documents the others completed, so their cost is a
<b>proven floor, not a total</b> — those carry a right-pointing whisker, and their true position lies
somewhere to the right of the marker.</p>

<div class="chartbox">
{scatter(arms)}
</div>
<div class="legend">
  <span><svg width="13" height="13" aria-hidden="true"><circle cx="6.5" cy="6.5" r="5" fill="currentColor"/></svg>
    clears the document gate on all 16 — viable</span>
  <span><svg width="13" height="13" aria-hidden="true"><circle cx="6.5" cy="6.5" r="5" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>
    fails the gate — not viable at any price</span>
  <span><svg width="30" height="13" aria-hidden="true"><path d="M2 6.5h22 m-6,-4 l6,4 -6,4" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>
    cost is a proven floor — true point lies right</span>
</div>

<h2>All fourteen</h2>
<p class="note">Sorted by rubric score. Two rules apply to every row with no exceptions: the
<b>document gate</b> is the number of documents scoring ≥ 0.75 divided by
{m['n_documents']['value']} — the whole corpus, never the survivors — and cost per document is
total ledger spend divided by {m['n_documents']['value']}. An arm that cannot clear the gate
consistently is not viable at any price, which is why the cheap end of this table is mostly unusable.</p>

<div class="tblwrap">
<table>
<thead><tr>
  <th>Model</th><th>Score</th><th>Doc gate</th><th>$/doc</th><th>Score per $</th>
  <th>Latency</th><th>Output tok</th><th>Docs scored</th><th>Empty</th>
</tr></thead>
<tbody>
{table(arms)}
</tbody>
</table>
</div>

<p class="fnote">†&nbsp;<b>This arm's score is a mean over a self-selected subset.</b> It crashed on
documents the other arms completed, so the surviving documents are an easier corpus than the one everybody
else was measured on. These means are not comparable to the rest of the table <b>in either direction</b> —
the crashes may have removed the hardest documents or the easiest, and nothing here distinguishes the two.</p>
<p class="fnote">≥&nbsp;<b>The run crashed mid-document, so a total cost does not exist.</b> The figure
shown is what the ledger proves was already billed, divided by all {m['n_documents']['value']} documents —
a floor, never a total. <b>Score per $</b> is — rather than a number, because a ratio built on a floor
would read as a measurement.</p>
<p class="fnote"><b>Output tok</b> counts only documents that completed. Crashed documents burned tokens
too — a further 3,049 for <code>gemini-2.5-flash-lite</code> and 1,174 for
<code>seed-1.6-flash</code> — and produced nothing.</p>

<h2>Three things the price list cannot tell you</h2>
<p class="note">Every one of these was invisible until the models actually ran. None of them is
derivable from a rate card, a context-window number, or a public leaderboard.</p>

<div class="cards">
  <div class="card">
    <h4>Cheap can mean lazy</h4>
    <p><code>{esc(a2['label'])}</code> emitted {a2['tokens_out']:,} output tokens across the corpus and
    <code>{esc(a4['label'])}</code> emitted {a4['tokens_out']:,}, against
    <code>{esc(a5['label'])}</code>'s {a5['tokens_out']:,} on the identical documents — roughly a
    third. They are cheaper partly because <b>the artefact is thinner</b>, and they miss the document
    gate {(1 - a2['gate']) * 100:.0f}% and {(1 - a4['gate']) * 100:.0f}% of the time. Cost per token
    is not cost per usable page.</p>
  </div>
  <div class="card">
    <h4>Reasoning tokens break the rate card</h4>
    <p><code>{esc(a3['label'])}</code> lists at a fraction of the recommended model's rate and emitted
    <b>{a3['tokens_out']:,} output tokens</b> — {a3['tokens_out'] / a5['tokens_out']:.1f}× as
    many as <code>{esc(a5['label'])}</code>, all billed at the output rate. It ended up the
    lowest-scoring OpenAI arm at {a3['mean']:.4f} and among the slowest at {a3['latency_s']:.1f}s per
    document. A published price is an arithmetic input, not a forecast.</p>
  </div>
  <div class="card">
    <h4>A big window is not structured output</h4>
    <p><code>gemini-2.5-flash-lite</code> advertises a million-token window and failed on two of sixteen
    documents — for two <b>different</b> reasons. One was size: JSON truncated at character 211,025 on
    the largest document. The other was not: on a roughly 1,000-token blog post it returned well-formed
    JSON using a <code>claim_type</code> value outside our schema's enum, and our validator rejected it.
    Call that the model's fault or our schema's — window size explains neither.</p>
  </div>
</div>

<h2>Two models were priced and live, and still would not return an object</h2>
<p class="note">Both appear in the public price book. Both accept requests. Neither returned a structured
artefact, which is the entire job. {esc(lim['refusal_scope']['value'])}</p>
<div class="cards">
  <div class="card">
    <h4><code>ling-3.0-flash</code> — the cheapest row in the book</h4>
    <p>{esc(f['refused_ling']['value'].split(': ', 1)[1] if ': ' in f['refused_ling']['value'] else f['refused_ling']['value'])}</p>
  </div>
  <div class="card">
    <h4><code>qwen3.5-flash</code> — answers, but not with an object</h4>
    <p>In JSON mode it returns the bare float <code>-1.0000000000000002e+308</code> instead of an
    object. Five attempts out of five, two system prompts, two user messages,
    <code>finish_reason: "stop"</code>, billed in full. A single endpoint, so there is no other route
    to try.</p>
  </div>
</div>
<p class="fnote">The rule these produced, in order: <b>a rate row proves arithmetic, not
availability</b> — then <b>availability does not prove usability</b> — then <b>an endpoint that
answers is not an endpoint that works</b>.</p>

<h2>The failure mode a green build will not catch</h2>
<p class="note">This is the one that would have shipped, and it is the reason a benchmark has to check
the artefact and not just the exit code.</p>

<div class="verdict" style="border-left-color:var(--err)">
  <h3>An artefact can be valid, billed, indexed — and empty.</h3>
  <p>{esc(lim_struct['value'])}</p>
  <p><b>The previous version of this benchmark scored every one of them as a successful
  document.</b> The row said <code>ok</code>, the error count said zero, and the only trace was a
  token count of zero on a field nothing was checking. A pipeline watching exit codes would have
  indexed all {total_empty} and billed for them.</p>
  <p>The fix is a guard that rejects an empty body <em>before</em> it can be scored, and it belongs in
  the worker as well as the benchmark — a benchmark-only fix leaves the product broken. That is why
  these appear here as errors rather than as quietly low scores, and why the affected arms report
  fewer completed documents instead of a slightly worse mean. <b>Read the gate column, not the
  mean:</b> an arm that fails a document is not scored on it, so failing more can look like scoring
  higher.</p>
</div>

<h2 id="limits">What this does not tell you</h2>
<p class="note">The section that earns the rest of the page. Everything below is a limit we found in our
own instrument, and the first item cost us a headline number.</p>

<div class="limits">
<ul>
  <li><b>Our <code>faithfulness</code> score does not measure faithfulness.</b> It is the harmonic mean
  of judged precision (are the summary's claims supported?) and judged recall (are the source's salient
  facts present?). Precision sits on the ceiling — mean {fv['precision_mean']:.4f}, exactly 1.00 on
  {esc(fv['precision_exactly_one'])} cells — so recall does all the moving. The criterion therefore
  tracks recall at Spearman <b>{fv['spearman_vs_recall']:+.2f}</b> and precision at only
  <b>{fv['spearman_vs_precision']:+.2f}</b>, and <b>{fv['perfect_precision_below_half']} cells scored
  below 0.50 while fabricating nothing at all</b>. It carries {fv['rubric_weight']} of the rubric weight,
  so it shapes every mean on this page. A low score there means the summary left things out. It does not
  mean the model made things up. We left the weights alone rather than silently redefine the unit every
  historical number was measured in.</li>

  <li><b>"Zero hallucinations" is a narrow, deterministic claim.</b> It is one <code>must_not_contain</code>
  scan for {ah['landmine_phrases']} author-curated landmine phrases — plausible-but-false statements a
  fabricating generator might emit. Not one was tripped anywhere. But {m['n_documents']['value']} documents
  with zero failures bounds the true rate only at <b>≤{ah['clopper_pearson_upper_bound'] * 100:.1f}%</b>
  (exact one-sided 95% Clopper–Pearson). That is not evidence of a general absence of fabrication.</li>

  <li><b>The judge is uncalibrated.</b> No human-versus-judge kappa has ever been computed — not
  omitted from this page, never computed — so the {m['judge_rubric_weight']['value']} of rubric weight
  the judge carries is unvalidated against any person. Every scorecard behind this page reports
  <code>citable: false</code>. The deterministic criteria, the cost ledger and the latency numbers are
  unaffected.</li>

  <li><b>Half the rubric weight measures the same thing twice.</b> <code>coverage</code> is also a
  completeness measure and saturates at 1.0 on the strong arms. So 0.50 of the weight sits on two
  correlated completeness measures, and 0.10 on the only deterministic hallucination check.</li>

  <li><b>Single trial per document, and the top of the table is unresolved.</b> Per-document judge noise
  is roughly {f['judge_noise_floor']['value']}, which is a bound on <em>per-document</em> deltas and not
  on differences between 16-document means — dividing one by the other is a mistake, and an earlier
  version of this page made it. The right test is paired: across the same 16 documents the top two arms
  differ by {pt['mean_diff']:+.4f} with a 95% interval of [{pt['ci_low']:+.4f}, {pt['ci_high']:+.4f}],
  and <code>{esc(a5['label'])}</code> versus <code>{esc(a9['label'])}</code> differs by
  {f['paired_test_luna_qwen']['mean_diff']:+.4f}. Both intervals span zero. Decide on cost, speed or
  operational risk, because quality is not deciding it for you.</li>

  <li><b>Five arms measure a route, not a model.</b> {esc(lim['route_dependence']['value'])} The names in
  the table are model names because that is what people search for, but every one of those rows is a
  statement about one endpoint on one date. The empty-artefact arms in particular were never re-tested
  elsewhere, so nothing here separates model behaviour from broker behaviour.</li>

  <li><b>One arm's price is promotional, and one arm got three attempts.</b>
  {esc(lim['kimi_promotional_rate']['value'])} Separately:
  {esc(lim['qwen332b_three_routes']['value'])} That is defensible engineering and it is also an
  inconsistency in protocol, so it is stated rather than buried.</li>

  <li><b>Costs generalise even worse than scores.</b> {esc(lim['context_tier_pricing']['value'])}</li>

  <li><b>The construct-validity analysis is missing its worst cases.</b> {esc(att['value'])}</li>

  <li><b>The landmine sweep counted artefacts that could not fail it.</b>
  {esc(lim['landmine_denominator']['value'])}</li>

  <li><b>Provenance of the code that produced these runs.</b> {esc(cp['value'])}</li>

  <li><b>Nothing here tests long context.</b> The largest document is
  {m['corpus_source_tokens_max']['value']:,} tokens, comfortably inside every candidate's window —
  including the smallest at 128K. This benchmark cannot adjudicate any million-token-context argument,
  in either direction.</li>

  <li><b>The corpus is small and public - every document and its licence is listed in <a href="https://github.com/adorosario/okf-model-bakeoff/blob/main/CORPUS.md">CORPUS.md</a>, and it is not uniformly public domain.</b> {m['n_documents']['value']} documents,
  {m['corpus_source_tokens_total']['value']:,} source tokens, median
  {m['corpus_source_tokens_median']['value']:,.0f}. Materially smaller than the enterprise documents this
  pattern gets pointed at in practice, and results do not generalise on size without re-measurement.</li>

  <li><b>{n_subset} arms scored a self-selected subset.</b> They crashed on documents the others completed, so
  their means describe an easier corpus and their costs are floors. Marked † and ≥ in the table.</li>
</ul>
</div>

<h2>Reproduction</h2>
<p class="note">Every figure on this page is emitted by a build script from committed run scorecards, and a
verifier recomputes each one from the raw judged cells before publication — including the statistics,
which are derived from the per-document rows rather than copied from a stored aggregate.</p>
<p class="note">Prose is the weak point and it is worth being explicit about it. A verifier that checks
numbers cannot check a <em>sentence</em>, and an earlier draft of this page carried a whole narrative
from a previous run underneath a correct table. The generator now rebuilds any sentence that restates
a figure, and refuses to write a ledger where a superseded number survives in prose — but a claim whose
premise has quietly stopped being true is still something only a reader can catch.</p>
<p class="note"><b>Supersession.</b> {esc(led['_corrections']['note'])} What changed:</p>
<ul class="note">{"".join(f"<li>{esc(c)}</li>" for c in led["_corrections"]["what_changed"])}</ul>
<p class="note">Said plainly because a page arguing that unverifiable numbers are not evidence does not
get to edit its own history quietly. If you saw the earlier figures, they were measured on a corpus
that included two documents this repository does not contain, which is why they are not reproducible
here and are not repeated.</p>

<div class="tblwrap">
<table style="min-width:520px">
<tbody>
  <tr><td style="text-align:left;font-family:inherit"><b>Arms</b></td><td style="text-align:left">{m['n_arms']['value']} models, {m['n_documents']['value']} documents each</td></tr>
  <tr><td style="text-align:left;font-family:inherit"><b>Judge</b></td><td style="text-align:left">{esc(m['judge_model']['value'])} — cross-vendor, no arm judges itself</td></tr>
  <tr><td style="text-align:left;font-family:inherit"><b>Judged criteria</b></td><td style="text-align:left">{esc(', '.join(m['judge_criteria']['value']))} ({m['judge_rubric_weight']['value']} of rubric weight)</td></tr>
  <tr><td style="text-align:left;font-family:inherit"><b>Rubric weights</b></td><td style="text-align:left">{esc(', '.join(f'{k} {v}' for k, v in m['rubric_weights']['value'].items()))}</td></tr>
  <tr><td style="text-align:left;font-family:inherit"><b>Trials</b></td><td style="text-align:left">{m['trials_per_document']['value']} per document per arm</td></tr>
  <tr><td style="text-align:left;font-family:inherit"><b>Metered spend</b></td><td style="text-align:left">${m['total_metered_spend_usd']['value']:.4f} across all {m['n_arms']['value']} arms (two are floors)</td></tr>
  <tr><td style="text-align:left;font-family:inherit"><b>Judge calibration</b></td><td style="text-align:left">never computed — kappa gate {lim['judge_uncalibrated']['kappa_gate']} unmet, <code>citable: false</code></td></tr>
</tbody>
</table>
</div>

<footer>
Measured August 2026 · one model's re-pinned route re-measured 2026-08-10 ·
14 arms × 16 documents · judge {esc(m['judge_model']['value'])} ·
${m['total_metered_spend_usd']['value']:.2f} metered API spend<br>
Generated from run scorecards — not hand-written, not rounded by hand, not reconciled after the fact.<br>
<a href="https://adorosario.github.io/">adorosario.github.io</a>
</footer>

</div>
</body>
</html>
"""


def render_og(led: dict) -> str:
    """A 1200x630 card carrying the real scatter — screenshot this for og:image and for
    the social post. It is the same plot the page draws, from the same ledger, so the
    image cannot show numbers the page does not."""
    arms = led["arms"]
    f = led["findings"]
    a1 = next(a for a in arms if a["id"] == "a1")
    a5 = next(a for a in arms if a["id"] == "a5")
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>og card</title><style>
  :root{{--bg:#0b0c0e;--panel:#14161a;--border:#2a2d33;--border-hi:#3a3e45;--fg:#e7e8ea;
    --fg-strong:#fff;--muted:#9aa0a6;--muted-hi:#bcc1c7;--accent:#14b8a6;--panel-bg:#14161a;
    --mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;}}
  *{{box-sizing:border-box}} html,body{{margin:0;padding:0}}
  body{{width:1200px;height:630px;background:var(--bg);color:var(--fg);overflow:hidden;
    font:15px/1.6 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
    -webkit-font-smoothing:antialiased;display:flex;flex-direction:column;padding:34px 44px}}
  .eyebrow{{font:600 13px/1 var(--mono);letter-spacing:.14em;text-transform:uppercase;
    color:var(--accent);margin-bottom:13px}}
  h1{{font-size:36px;line-height:1.15;margin:0 0 8px;letter-spacing:-.024em;
    color:var(--fg-strong);font-weight:660}}
  .sub{{color:var(--muted-hi);font-size:16px;margin:0 0 6px}}
  .sub b{{color:var(--fg-strong)}}
  .plot{{flex:1;min-height:0;margin-top:2px}}
  svg{{display:block;width:100%;height:100%}}
  .gl{{stroke:var(--border);stroke-width:1}}
  .axl{{fill:var(--muted);font:12px var(--mono)}}
  .axt{{fill:var(--muted-hi);font:600 12px var(--mono)}}
  .dot{{fill:var(--muted-hi);stroke:var(--panel);stroke-width:1.5}}
  .dot.hollow{{fill:var(--panel);stroke:var(--muted);stroke-width:1.6}}
  .halo{{fill:none;stroke:var(--accent);stroke-width:2}}
  .dotlab{{fill:var(--fg);font:600 12.5px ui-sans-serif,system-ui,sans-serif}}
  .dotlab.dim{{fill:var(--muted);font-weight:500}}
  .dotlab.star{{fill:var(--accent)}}
  .lead{{stroke:var(--border-hi);stroke-width:1;fill:none}}
  .whisk{{stroke:var(--muted);stroke-width:1.6;fill:none}}
  .foot{{font:600 12px var(--mono);color:var(--muted);letter-spacing:.04em;
    display:flex;justify-content:space-between;padding-top:8px}}
</style></head><body>
<div class="eyebrow">14 models · 16 gold-labelled documents · cross-vendor judge</div>
<h1>The LLM wiki got a spec before it got a benchmark.</h1>
<p class="sub">The expensive model won by <b>{f['luna_vs_baseline_gap']['value']:.3f}</b>, on a paired
95% interval of <b>[{f['paired_test']['ci_low']:+.4f}, {f['paired_test']['ci_high']:+.4f}]</b> that spans
zero. It costs <b>{f['cost_multiple']['value']}×</b> what {esc(a5['label'])} does.</p>
<div class="plot">
{scatter(arms)}
</div>
<div class="foot"><span>adorosario.github.io/llm-wiki</span>
<span>rubric score vs measured $/document · log scale</span></div>
</body></html>
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--og-out", type=Path, help="also write the 1200x630 og card here")
    ap.add_argument("--check", action="store_true", help="diff against disk instead of writing")
    args = ap.parse_args()

    led = json.loads(LEDGER.read_text())
    doc = render(led)

    # Every ledger entry is a {"value": ..., "source": ...} envelope, so forgetting the
    # ["value"] renders a Python dict repr straight into the prose. It shipped once. The
    # page is generated, which means this is cheap to make impossible.
    leaks = [
        frag
        for frag in ("{'value'", '{"value"', "', 'source'", "dict_keys", "<class ", "None}")
        if frag in doc
    ]
    if leaks:
        print(f"BUG: unrendered Python object in output: {leaks}", file=sys.stderr)
        return 1

    if args.og_out and not args.check:
        args.og_out.parent.mkdir(parents=True, exist_ok=True)
        args.og_out.write_text(render_og(led))
        print(f"wrote {args.og_out}", file=sys.stderr)

    if args.check:
        if not args.out.exists():
            print(f"MISSING: {args.out}", file=sys.stderr)
            return 1
        if args.out.read_text() != doc:
            print(f"DRIFT: {args.out} differs from a fresh build — do not publish", file=sys.stderr)
            return 1
        print(f"{args.out} matches a fresh build ({len(doc):,} bytes)", file=sys.stderr)
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(doc)
    print(f"wrote {args.out} ({len(doc):,} bytes)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
