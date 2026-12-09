"""Build a local, self-contained review tool for validating the error audit.

    python scripts/build_validation_app.py
    then open runs/_audit/validate.html in a browser

F27 classifies all 2,100 errors by string matching alone, with no model in the
loop. That is the right design for a study arguing model output needs
verification, but the extractors and the class boundaries are still the
author's, and an unreviewed instrument is an unreviewed instrument. This builds
the review.

Three design choices carry the validity of the result.

**The machine's answer is hidden until the reviewer commits.** Shown up front
it would produce an assent rate, which is worth nothing: people agree with a
label in front of them. Hidden, it produces an agreement rate, which is a
measurement. The same applies to the checker scores, which stay behind a
toggle.

**Allocation is equal per class, not proportional.** Proportional sampling
would spend 24% of the budget on `model_wrong`, which carries no claim, and
leave 2% for `both_unsupported`. Equal allocation gives every class enough
cases to detect that it is broken. The overall figure is then reweighted to
population shares, which `validation_agreement.py` does.

**Everything stays on this machine.** The reports are public TCGA text, but a
local file needs no uploading and no account, so there is nothing to weigh up.

Output is one HTML file with the data inlined. No server, no network, no
install.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tbv import audit, data  # noqa: E402

AUDIT_CSV = ROOT / "runs" / "_audit" / "audit.csv"
OUT = ROOT / "runs" / "_audit" / "validate.html"

# Shown to the reviewer as the decision guide. Deliberately phrased as the
# question to ask rather than the rule the code applies, so a reviewer who
# disagrees with the rule can still answer the question.
GUIDE = [
    ("fabricated_evidence",
     "The quote the model gave is not in the report at all.",
     "Search the report for the quoted text. Not there, or wildly different? This."),
    ("abstained_label_absent",
     "Model said 'not stated', and the registry's value really is absent.",
     "The model declined, and it was right to: nothing in the report gives that value."),
    ("registry_contradicts_text",
     "The report states the model's answer and never the registry's.",
     "The pathologist wrote what the model said. The registry says something else."),
    ("derived_from_prose",
     "No value is written; the model inferred one from a description.",
     "Report describes size, depth or invasion but names no category. Model deduced it."),
    ("both_unsupported",
     "Neither the registry's value nor the model's is in the report.",
     "A value of this field is written, but it matches neither side."),
    ("ambiguous_multiple",
     "The report states several different values for this field.",
     "Two specimens, two grades. No single answer is correct."),
    ("model_missed",
     "The value is written in the report and the model abstained anyway.",
     "A plain reading failure: it was there and the model said 'not stated'."),
    ("model_wrong",
     "The value is written and the model gave a different one.",
     "A plain reading failure: it was there and the model misread it."),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--per-class", type=int, default=13,
                   help="cases sampled per mechanical class")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    if not AUDIT_CSV.exists():
        raise SystemExit(f"{AUDIT_CSV} not found; run scripts/audit_errors.py first")

    rows = list(csv.DictReader(AUDIT_CSV.open(encoding="utf-8")))
    df = data.load()
    text_by_barcode = dict(zip(df.barcode, df.text))

    by_class: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_class[r["mechanical_class"]].append(r)

    # One report in the corpus is degenerate: TCGA-EC-A24G contains the two
    # characters "1.". Its classification is trivially correct and there is
    # nothing for a reviewer to read, so asking about it wastes a case. It is
    # the only report under 50 characters; short-but-real reports, of which
    # there are about a hundred, are deliberately left in the sample because
    # they are a genuine sub-population the reviewer should see.
    MIN_CHARS = 20
    for cls in list(by_class):
        by_class[cls] = [r for r in by_class[cls]
                         if len(text_by_barcode.get(r["barcode"], "")) >= MIN_CHARS]

    rng = random.Random(args.seed)
    picked: list[dict] = []
    for cls in audit.CLASSES:
        pool = by_class.get(cls, [])
        if not pool:
            continue
        picked.extend(rng.sample(pool, min(args.per_class, len(pool))))
    rng.shuffle(picked)

    cases = []
    for i, r in enumerate(picked):
        cases.append({
            "i": i,
            "barcode": r["barcode"],
            "field": r["field"],
            "condition": r["condition"],
            "model": r["model"],
            "gold": r["gold"],
            "predicted": r["predicted"],
            "evidence": r["evidence"],
            "stated_values": r["stated_values"],
            "report": text_by_barcode.get(r["barcode"], ""),
            # Withheld from the UI until the reviewer has answered.
            "machine_class": r["mechanical_class"],
            "span_score": r["span_score"],
            "judge_verdict": r["judge_verdict"],
            "judge_score": r["judge_score"],
            "nli_general": r["nli_general"],
            "nli_medical": r["nli_medical"],
        })

    population = {cls: len(by_class.get(cls, [])) for cls in audit.CLASSES}
    payload = json.dumps({"cases": cases, "guide": GUIDE,
                          "population": population,
                          "n_errors_total": len(rows)})
    # A literal </script> inside the JSON would close the tag early.
    payload = payload.replace("</", "<\\/")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(TEMPLATE.replace("__DATA__", payload), encoding="utf-8")

    print(f"{len(cases)} cases across {len({c['machine_class'] for c in cases})} classes")
    print(f"\nopen: {OUT}")
    print("\nper class sampled / available in the full audit:")
    for cls in audit.CLASSES:
        n = sum(c["machine_class"] == cls for c in cases)
        if population.get(cls):
            print(f"  {cls:<26} {n:>3} / {population[cls]:>5}")


TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Error audit validation</title>
<style>
  :root {
    --bg:#ffffff; --fg:#16181d; --muted:#6b7280; --line:#e3e6ea;
    --accent:#1f4e79; --ok:#0f7b3f; --no:#a4303f; --chip:#f3f5f7;
  }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) {
      --bg:#14161a; --fg:#e8eaed; --muted:#9aa2ad; --line:#2a2e35;
      --accent:#7fb3e8; --ok:#4cc38a; --no:#e5707e; --chip:#1d2026;
    }
  }
  :root[data-theme="dark"] {
    --bg:#14161a; --fg:#e8eaed; --muted:#9aa2ad; --line:#2a2e35;
    --accent:#7fb3e8; --ok:#4cc38a; --no:#e5707e; --chip:#1d2026;
  }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
    font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; }
  .wrap { max-width:1180px; margin:0 auto; padding:0 16px 64px; }
  header { position:sticky; top:0; background:var(--bg); border-bottom:1px solid var(--line);
    padding:12px 0; z-index:10; }
  .bar { display:flex; align-items:center; gap:14px; flex-wrap:wrap; }
  h1 { font-size:16px; margin:0; font-weight:600; }
  .prog { flex:1; min-width:140px; height:6px; background:var(--chip); border-radius:3px; overflow:hidden; }
  .prog i { display:block; height:100%; background:var(--accent); width:0; }
  .muted { color:var(--muted); font-size:13px; }
  button { font:inherit; cursor:pointer; border:1px solid var(--line);
    background:var(--chip); color:var(--fg); padding:7px 12px; border-radius:7px; }
  button:hover { border-color:var(--accent); }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:20px; margin-top:18px; }
  @media (max-width:900px) { .grid { grid-template-columns:1fr; } }
  .card { border:1px solid var(--line); border-radius:10px; padding:14px; }
  .card h2 { font-size:12px; text-transform:uppercase; letter-spacing:.07em;
    color:var(--muted); margin:0 0 10px; font-weight:600; }
  .kv { display:grid; grid-template-columns:auto 1fr; gap:6px 12px; font-size:14px; }
  .kv b { color:var(--muted); font-weight:500; white-space:nowrap; }
  .val { font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:13.5px; }
  .report { white-space:pre-wrap; font-family:ui-monospace,SFMono-Regular,Menlo,monospace;
    font-size:12.8px; line-height:1.6; max-height:50vh; overflow:auto;
    background:var(--chip); border-radius:8px; padding:12px; }
  mark { background:#ffe9a8; color:#000; padding:0 2px; border-radius:2px; }
  .choices { display:grid; gap:7px; margin-top:4px; }
  .choice { display:grid; grid-template-columns:26px 1fr; gap:10px; text-align:left;
    align-items:start; padding:9px 11px; }
  .choice kbd { background:var(--bg); border:1px solid var(--line); border-radius:4px;
    padding:1px 5px; font-size:12px; font-family:inherit; }
  .choice .t { font-weight:600; font-size:13.5px; }
  .choice .d { color:var(--muted); font-size:12.5px; margin-top:2px; }
  .reveal { margin-top:14px; border-top:1px solid var(--line); padding-top:12px; }
  .agree { color:var(--ok); font-weight:600; }
  .disagree { color:var(--no); font-weight:600; }
  textarea { width:100%; font:inherit; padding:8px; border-radius:7px;
    border:1px solid var(--line); background:var(--bg); color:var(--fg); }
  .done { text-align:center; padding:48px 16px; }
  .hide { display:none; }
  details { margin-top:10px; }
  summary { cursor:pointer; color:var(--muted); font-size:13px; }
  table { border-collapse:collapse; width:100%; font-size:13px; margin-top:8px; }
  th,td { text-align:left; padding:5px 8px; border-bottom:1px solid var(--line); }
</style>
</head>
<body>
<header><div class="wrap bar">
  <h1>Error audit validation</h1>
  <div class="prog"><i id="pbar"></i></div>
  <span class="muted" id="count"></span>
  <button id="back">Back</button>
  <button id="save" class="primary">Export</button>
  <button id="load">Resume from file</button>
  <input type="file" id="file" class="hide" accept=".json">
</div></header>

<div class="wrap">
  <div id="app"></div>
  <div id="finish" class="done hide">
    <h2>All done</h2>
    <p class="muted">Press Export, save the JSON into <code>runs/_audit/</code>,<br>
      then run <code>python scripts/validation_agreement.py</code></p>
    <p><button class="primary" id="save2">Export results</button></p>
  </div>

  <details>
    <summary>What this is for, and how to decide</summary>
    <p class="muted" style="max-width:70ch">Every one of the
    <span id="ntot"></span> wrong extractions has been classified by cause using
    string matching only, with no model involved. You are checking whether those
    classifications are right. The machine's answer is hidden until you commit to
    yours, so that this measures agreement rather than assent. Answer the question
    the category asks, not the rule you think the code uses. If two fit, pick the
    one earlier in the list; if none does, choose Unsure and say why.</p>
    <table id="guidetable"></table>
  </details>
</div>

<script>
const DATA = __DATA__;
const CASES = DATA.cases, GUIDE = DATA.guide;
const KEY = "tbv-audit-validation-v2";
let answers = {}, cur = 0, revealed = false;

try { const s = localStorage.getItem(KEY);
      if (s) { const o = JSON.parse(s); answers = o.answers || {}; cur = o.cur || 0; } }
catch (e) { /* file:// origins and private windows can both refuse storage */ }

function persist() {
  try { localStorage.setItem(KEY, JSON.stringify({answers, cur})); } catch (e) {}
}
const esc = s => (s==null?"":String(s)).replace(/[&<>]/g,
  c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));

// Highlight the model's quote inside the report. Whitespace is normalised on
// both sides because OCR text and the quote rarely agree on spacing, and the
// first run of this tool highlighted nothing at all for that reason.
function highlight(report, quote) {
  if (!quote || quote.length < 8) return esc(report);
  const norm = s => s.replace(/\s+/g, " ");
  const r = norm(report), q = norm(quote);
  let at = r.toLowerCase().indexOf(q.toLowerCase());
  if (at < 0) {
    const head = q.slice(0, Math.max(14, Math.floor(q.length/2)));
    at = r.toLowerCase().indexOf(head.toLowerCase());
    if (at < 0) return esc(report);
    return esc(r.slice(0,at))+"<mark>"+esc(r.slice(at,at+head.length))+"</mark>"+esc(r.slice(at+head.length));
  }
  return esc(r.slice(0,at))+"<mark>"+esc(r.slice(at,at+q.length))+"</mark>"+esc(r.slice(at+q.length));
}

function render() {
  const done = Object.keys(answers).length;
  document.getElementById("pbar").style.width = (100*done/CASES.length)+"%";
  document.getElementById("count").textContent = done+" / "+CASES.length+" answered";
  document.getElementById("ntot").textContent = DATA.n_errors_total.toLocaleString();

  if (cur >= CASES.length) {
    document.getElementById("app").innerHTML = "";
    document.getElementById("finish").classList.remove("hide");
    return;
  }
  document.getElementById("finish").classList.add("hide");
  const c = CASES[cur], prev = answers[c.i];

  let h = '<div class="grid"><div>';
  h += '<div class="card"><h2>Case '+(cur+1)+' of '+CASES.length+'</h2><div class="kv">';
  h += '<b>field</b><span class="val">'+esc(c.field)+'</span>';
  h += '<b>registry says</b><span class="val">'+esc(c.gold||"(none)")+'</span>';
  h += '<b>model said</b><span class="val">'+esc(c.predicted||"(none)")+'</span>';
  h += '<b>model quoted</b><span class="val">'+esc(c.evidence||"(nothing)")+'</span>';
  h += '<b>values found<br>in report</b><span class="val">'+esc(c.stated_values||"(none found)")+'</span>';
  h += '<b>report / model</b><span class="muted">'+esc(c.barcode)+' / '+esc(c.model)+' / '+esc(c.condition)+'</span>';
  h += '</div></div>';
  h += '<div class="card" style="margin-top:14px"><h2>Report (model\'s quote highlighted)</h2>';
  h += '<div class="report">'+highlight(c.report, c.evidence)+'</div></div></div>';

  h += '<div><div class="card"><h2>What happened here?</h2><div class="choices">';
  GUIDE.forEach(([cls, title, desc], n) => {
    const sel = prev && prev.verdict === cls ? ' style="border-color:var(--accent)"' : '';
    h += '<button class="choice" data-cls="'+cls+'"'+sel+'><kbd>'+(n+1)+'</kbd><span>'+
         '<span class="t">'+esc(title)+'</span><span class="d">'+esc(desc)+'</span></span></button>';
  });
  h += '<button class="choice" data-cls="unsure"><kbd>u</kbd><span><span class="t">Unsure</span>'+
       '<span class="d">Cannot tell from the report, or none of these fit.</span></span></button>';
  h += '</div>';
  h += '<textarea id="note" rows="2" placeholder="Note (optional, but valuable when you disagree or are unsure)">'+
       esc(prev && prev.note || "")+'</textarea>';

  if (prev || revealed) {
    const mc = c.machine_class;
    const ok = prev && prev.verdict === mc;
    h += '<div class="reveal"><div>machine said: <span class="val">'+esc(mc)+'</span> '+
         (prev ? (ok ? '<span class="agree">you agree</span>'
                     : '<span class="disagree">you disagree</span>') : '')+'</div>';
    h += '<details><summary>checker scores for this case</summary><div class="kv" style="margin-top:8px">'+
         '<b>span</b><span class="val">'+esc(c.span_score)+'</span>'+
         '<b>NLI general</b><span class="val">'+esc(c.nli_general)+'</span>'+
         '<b>NLI clinical</b><span class="val">'+esc(c.nli_medical)+'</span>'+
         '<b>judge</b><span class="val">'+esc(c.judge_verdict)+' ('+esc(c.judge_score)+')</span>'+
         '</div></details>';
    h += '<p><button class="primary" id="next">Next case &rarr;</button></p></div>';
  }
  h += '</div></div></div>';
  document.getElementById("app").innerHTML = h;

  document.querySelectorAll(".choice").forEach(b => b.onclick = () => choose(b.dataset.cls));
  const nx = document.getElementById("next");
  if (nx) nx.onclick = () => { cur++; revealed = false; persist(); render(); };
}

function choose(cls) {
  const c = CASES[cur];
  const note = (document.getElementById("note")||{}).value || "";
  answers[c.i] = {barcode:c.barcode, field:c.field, machine_class:c.machine_class,
                  verdict:cls, note:note};
  revealed = true; persist(); render();
}

document.addEventListener("keydown", e => {
  if (e.target.tagName === "TEXTAREA") return;
  if (cur >= CASES.length) return;
  if (e.key >= "1" && e.key <= String(GUIDE.length)) choose(GUIDE[+e.key-1][0]);
  else if (e.key.toLowerCase() === "u") choose("unsure");
  else if (e.key === "Enter" && answers[CASES[cur].i]) {
    cur++; revealed = false; persist(); render();
  }
});

function exportJSON() {
  const out = {saved: new Date().toISOString(), n_cases: CASES.length,
               population: DATA.population, answers: answers};
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 2)],
                                        {type:"application/json"}));
  a.download = "validation_answers.json";
  a.click();
}
document.getElementById("save").onclick = exportJSON;
document.getElementById("save2").onclick = exportJSON;
document.getElementById("back").onclick = () => {
  if (cur > 0) { cur--; revealed = false; persist(); render(); }
};
document.getElementById("load").onclick = () => document.getElementById("file").click();
document.getElementById("file").onchange = ev => {
  const f = ev.target.files[0]; if (!f) return;
  const fr = new FileReader();
  fr.onload = () => {
    try {
      const o = JSON.parse(fr.result);
      answers = o.answers || {};
      cur = Math.min(Object.keys(answers).length, CASES.length);
      revealed = false; persist(); render();
    } catch (e) { alert("Could not read that file."); }
  };
  fr.readAsText(f);
};

const gt = document.getElementById("guidetable");
gt.innerHTML = "<tr><th>category</th><th>the question it answers</th></tr>" +
  GUIDE.map(([c,t,d]) => "<tr><td class='val'>"+esc(c)+"</td><td>"+esc(t)+
            "<br><span class='muted'>"+esc(d)+"</span></td></tr>").join("");

render();
</script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
