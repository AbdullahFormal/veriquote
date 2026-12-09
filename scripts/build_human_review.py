"""Build the human review tool: the same 200 cases the Claude and qwen3 reviewers saw.

    python scripts/build_human_review.py
    then open runs/_audit/human_review.html in any browser (works offline)

Part A (100 cases): does the report state the registry's value? This checks the
released label audit. Part B (100 cases): when the model and the registry
disagree, who is out of step with the report? This checks the error audit.

The rubric is the one the language-model reviewers were given, reworded only for
a human reader. The machine's answers are not in the file at all, so the review
is blind. Verdicts autosave in the browser and are exported as a CSV, which
scripts/score_human_review.py scores against the audit and the other reviewers.
Reports are public, de-identified TCGA text.
"""
import html
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = os.path.join(ROOT, "runs", "_audit")
FIELD = {"t": "Pathologic T category", "grade": "Histologic grade", "histology": "Histologic type"}

RUBRIC_A = """
<p>You see one report, a field and the value a cancer registry recorded for it. Read the whole
report and choose what it states about that field, compared with the registry value.</p>
<p><b>For T category or grade:</b></p>
<ul>
<li><b>Stated</b>: the report states the registry's value, and no competing value for the tumour.</li>
<li><b>Ambiguous</b>: the report states the registry's value and also a different one
(e.g. two tumours with different T categories, or a grade range such as "II-III").</li>
<li><b>Contradicted</b>: the report states a value for the field, but never the registry's.</li>
<li><b>Absent</b>: the report states no value for the field.</li>
</ul>
<p>The same category in another form counts as the registry's value: "pT2a" for T2a,
"moderately differentiated" for G2, "3/3" for G3, "high grade" for G3. A coarser value does
not (report "pT1" when the registry says T1a). These are <i>not</i> values for the field:
specimen block labels ("T1-3", "G1 - lymph nodes"), option lists printed on a form, Gleason
scores, nuclear grade written beside a FIGO/WHO grade, dysplasia grades, hepatitis grades.</p>
<p><b>For histologic type:</b> <b>Named</b> if the report names the registry's diagnosis in the
same or equivalent words (e.g. urothelial carcinoma for transitional cell carcinoma),
otherwise <b>Not named</b>.</p>
"""

RUBRIC_B = """
<p>You see one report, the value a cancer registry recorded, and the value a language model
extracted with the quote it gave. They disagree. Read the whole report and decide who is out
of step with the report.</p>
<ul>
<li><b>Registry</b>: the registry, not the model, is out of step with the report. Use this when
the report states the model's value and never the registry's; or states several competing
values, the registry's among them; or states no value at all and the model correctly said
"not stated".</li>
<li><b>Model</b>: the model is wrong with respect to the report. Use this when the report states
the registry's value and the model gave something else or said "not stated"; or when the report
states no value and the model inferred one (e.g. a T category from tumour size) that differs
from the registry's; or when the model's quote is not in the report.</li>
<li><b>Artefact</b>: no real disagreement; the model's answer is the registry's value written
differently ("3/3" for G3, "moderately differentiated" for G2, "pT2a" for T2a).</li>
</ul>
<p>Judge only from the report text. Gleason scores, nuclear grade beside a FIGO grade,
dysplasia and hepatitis grades are not the tumour grade.</p>
"""


def main():
    rep = pd.read_csv(os.path.join(ROOT, "data", "raw", "TCGA_Reports.csv"))
    rep["barcode"] = rep.patient_filename.str.split(".").str[0]
    text = dict(zip(rep.barcode, rep.text))
    a = pd.read_csv(os.path.join(A, "release_val2_sample.csv"))
    b = pd.read_csv(os.path.join(A, "validation2_sample.csv"))
    cases = []
    for r in a.itertuples():
        opts = ["named", "not_named"] if r.field == "histology" else ["stated", "ambiguous", "contradicted", "absent"]
        cases.append({"part": "A", "n": int(r.n), "field": FIELD[r.field], "registry": str(r.registry_value),
                      "report": text[r.barcode], "options": opts})
    for r in b.itertuples():
        cases.append({"part": "B", "n": int(r.n), "field": FIELD[r.field], "registry": str(r.gold),
                      "model": str(r.predicted), "quote": "" if pd.isna(r.evidence) else str(r.evidence),
                      "report": text[r.barcode], "options": ["registry", "model", "artefact"]})
    page = TEMPLATE.replace("__DATA__", json.dumps(cases).replace("</", "<" + chr(92) + "/")).replace("__RA__", RUBRIC_A).replace("__RB__", RUBRIC_B)
    out = os.path.join(A, "human_review.html")
    open(out, "w", encoding="utf-8").write(page)
    print(f"wrote {out} ({len(cases)} cases)")


TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label Audit Review</title>
<style>
:root{--bg:#f7f7f5;--card:#fff;--ink:#1f2328;--muted:#5b616b;--line:#d9dce1;--acc:#1d4ed8;--hl:#fde68a;--ok:#15803d}
@media (prefers-color-scheme:dark){:root{--bg:#16181c;--card:#1f2228;--ink:#e6e8eb;--muted:#a0a6b0;--line:#343842;--acc:#7aa2ff;--hl:#7a5d00;--ok:#4ade80}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
header{position:sticky;top:0;background:var(--card);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap;z-index:2}
header b{font-size:16px}.bar{flex:1;min-width:120px;height:8px;background:var(--line);border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--ok)}
main{max-width:1100px;margin:0 auto;padding:16px;display:grid;grid-template-columns:minmax(0,1fr) 340px;gap:16px}
@media (max-width:860px){main{grid-template-columns:1fr}}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}
pre{white-space:pre-wrap;word-wrap:break-word;font:13.5px/1.55 ui-monospace,Consolas,monospace;margin:0;max-height:70vh;overflow:auto}
mark{background:var(--hl);color:inherit;border-radius:3px}
.kv{display:grid;grid-template-columns:auto 1fr;gap:4px 10px;margin:6px 0 10px}.kv span:nth-child(odd){color:var(--muted)}
.opts{display:grid;gap:8px;margin:10px 0}.opts button{padding:10px;border:1px solid var(--line);border-radius:8px;background:transparent;color:var(--ink);font:inherit;text-align:left;cursor:pointer}
.opts button.on{border-color:var(--acc);outline:2px solid var(--acc)}
textarea,input{width:100%;font:inherit;padding:8px;border:1px solid var(--line);border-radius:8px;background:transparent;color:var(--ink)}
.nav{display:flex;gap:8px;margin-top:10px}.nav button,header button{padding:8px 12px;border-radius:8px;border:1px solid var(--line);background:transparent;color:var(--ink);font:inherit;cursor:pointer}
.primary{background:var(--acc)!important;color:#fff!important;border-color:var(--acc)!important}
details{margin-bottom:10px}summary{cursor:pointer;color:var(--acc)}.muted{color:var(--muted);font-size:13px}
.tag{display:inline-block;padding:1px 8px;border-radius:99px;border:1px solid var(--line);font-size:12px;color:var(--muted)}
</style></head><body>
<header><b>Label audit review</b><span id="pos" class="tag"></span><div class="bar"><i id="prog"></i></div>
<input id="who" placeholder="Your initials" style="width:130px">
<button id="exp" class="primary">Export CSV</button></header>
<main><section class="card"><div class="muted" id="hint"></div><pre id="rep"></pre></section>
<aside class="card" style="align-self:start;position:sticky;top:64px;max-height:calc(100vh - 80px);overflow:auto">
<div class="kv" id="kv"></div><div class="opts" id="opts"></div>
<textarea id="note" rows="2" placeholder="Optional note"></textarea>
<div class="nav"><button id="prev">Back</button><button id="next" class="primary">Next unanswered</button></div>
<details id="rub" style="margin-top:12px"><summary>Instructions for this part</summary><div id="rubtext"></div></details>
<p class="muted">Keys: 1-4 choose, arrows move. Answers save in this browser automatically. Export when done and send the CSV.</p></aside></main>
<script>
const CASES=__DATA__, RA=`__RA__`, RB=`__RB__`, KEY="tbv-human-review-v1";
let st={i:0,ans:{},who:""};try{st=Object.assign(st,JSON.parse(localStorage.getItem(KEY)||"{}"))}catch(e){}
const $=id=>document.getElementById(id), id=c=>c.part+c.n;
function save(){try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}}
function esc(s){return s.replace(/[&<>]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]))}
function render(){const c=CASES[st.i],a=st.ans[id(c)]||{};
 $("pos").textContent=`Part ${c.part} · ${st.i+1} / ${CASES.length}`;
 const done=CASES.filter(x=>st.ans[id(x)]&&st.ans[id(x)].v).length;$("prog").style.width=(100*done/CASES.length)+"%";
 $("rubtext").innerHTML=c.part=="A"?RA:RB;
 let rep=esc(c.report);if(c.part=="B"&&c.quote){const q=esc(c.quote.trim());const k=rep.indexOf(q);if(k>=0)rep=rep.slice(0,k)+"<mark>"+q+"</mark>"+rep.slice(k+q.length)}
 $("rep").innerHTML=rep;$("rep").scrollTop=0;
 $("hint").textContent=c.part=="A"?"Part A: does the report state the registry's value?":"Part B: who is out of step with the report? (the model's quote is highlighted if found)";
 let kv=`<span>Field</span><span>${esc(c.field)}</span><span>Registry</span><span><b>${esc(c.registry)}</b></span>`;
 if(c.part=="B")kv+=`<span>Model</span><span><b>${esc(c.model)}</b></span><span>Quote</span><span>${esc(c.quote||"(none)")}</span>`;
 $("kv").innerHTML=kv;
 $("opts").innerHTML=c.options.map(o=>`<button data-o="${o}" class="${a.v==o?"on":""}">${o.replace("_"," ")}</button>`).join("");
 $("opts").querySelectorAll("button").forEach(b=>b.onclick=()=>{st.ans[id(c)]=Object.assign(st.ans[id(c)]||{},{v:b.dataset.o});save();render()});
 $("note").value=a.note||"";$("who").value=st.who||"";
 if(!localStorage.getItem(KEY+"-seen-"+c.part)){$("rub").open=true;try{localStorage.setItem(KEY+"-seen-"+c.part,"1")}catch(e){}}}
$("note").oninput=e=>{const c=CASES[st.i];st.ans[id(c)]=Object.assign(st.ans[id(c)]||{},{note:e.target.value});save()};
$("who").oninput=e=>{st.who=e.target.value;save()};
$("prev").onclick=()=>{st.i=Math.max(0,st.i-1);save();render()};
$("next").onclick=()=>{for(let k=1;k<=CASES.length;k++){const j=(st.i+k)%CASES.length;if(!(st.ans[id(CASES[j])]||{}).v){st.i=j;save();render();return}}alert("All cases answered. Export the CSV.")};
document.addEventListener("keydown",e=>{if(e.target.tagName=="TEXTAREA"||e.target.tagName=="INPUT")return;const c=CASES[st.i];const k=parseInt(e.key);
 if(k>=1&&k<=c.options.length){st.ans[id(c)]=Object.assign(st.ans[id(c)]||{},{v:c.options[k-1]});save();render()}
 if(e.key=="ArrowRight")$("next").click();if(e.key=="ArrowLeft")$("prev").click()});
$("exp").onclick=()=>{const rows=[["reviewer","part","n","verdict","note"]];CASES.forEach(c=>{const a=st.ans[id(c)]||{};rows.push([st.who||"",c.part,c.n,a.v||"",(a.note||"").replace(/"/g,"'")])});
 const csv=rows.map(r=>r.map(x=>`"${x}"`).join(",")).join("\n");const u=URL.createObjectURL(new Blob([csv],{type:"text/csv"}));
 const l=document.createElement("a");l.href=u;l.download=`human_review_${(st.who||"reviewer").replace(/\W/g,"")}.csv`;l.click()};
render();
</script></body></html>"""

if __name__ == "__main__":
    main()
