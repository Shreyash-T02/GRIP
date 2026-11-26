"""GRIP-FINAL-2 §10 error review (owner categorizes the sampled clips; no label or model is changed).

  python -I pipeline/error_review.py serve [--port 8765] [--out DIR]   # http://127.0.0.1:8765
  python -I pipeline/error_review.py write [--out DIR]                 # error_review.csv + error_review.md

Answers are appended to DIR/error_review.jsonl; the latest answer per clip counts. error_sample.csv is only read.
"""
import argparse, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "annotations/clips"
CATS = ["occluded cube", "edge-of-workspace position", "cube small or far in view", "policy hesitation",
        "gripper near cube, outcome not visible at t0", "label doubt", "no visible cause", "other (say in note)"]
LOCK = threading.Lock()


def sample():
    s = pd.read_csv(ROOT / "runs/core/error_sample.csv")
    lab = pd.read_csv(ROOT / "annotations/labels_final.csv")[["attempt_id", "anon"]]
    s = s.drop(columns=["category", "note"], errors="ignore").merge(lab, on="attempt_id", validate="one_to_one")
    assert len(s) == 30 and (s.label != s.pred).sum() == (s.kind == "error").sum()
    order = np.random.default_rng(467).permutation(len(s))   # errors and correct clips interleaved
    return s.iloc[order].reset_index(drop=True)


def load(out):
    p = out / "error_review.jsonl"
    rows = [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []
    ans = {r["attempt_id"]: r for r in rows if r["kind"] == "answer"}
    imp = [r for r in rows if r["kind"] == "improvements"]
    return ans, (imp[-1] if imp else None)


def append(out, ev):
    ev.update(ts=time.time(), time=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    with LOCK, open(out / "error_review.jsonl", "a") as f:
        f.write(json.dumps(ev) + "\n")


def write(out):
    s, (ans, imp) = sample(), load(out)
    s["category"] = s.attempt_id.map(lambda a: ans[a]["category"] if a in ans else "")
    s["note"] = s.attempt_id.map(lambda a: ans[a].get("note", "") if a in ans else "")
    s = s.sort_values(["kind", "attempt_id"], ascending=[False, True])
    s.drop(columns=["anon"]).to_csv(out / "error_review.csv", index=False)
    done = s[s.category != ""]
    tab = done.pivot_table(index="category", columns="kind", values="attempt_id", aggfunc="count", fill_value=0)
    L = ["# Error review (GRIP-FINAL-2 §10)", "",
         "Model: MLP, chosen by inner-CV balanced accuracy before outer results were read. "
         "Sample: seed-467 random 20 of 60 errors, plus 10 random correct predictions, all outer out-of-fold.",
         "Nothing was retuned or relabeled because of this review.", "",
         f"Reviewed: {len(done)} of {len(s)}", "", "## Category counts", "", tab.to_string(), "",
         "## Clips", "", "| Attempt | True | Predicted | p(success) | Kind | Category | Note |", "|---|---|---|---|---|---|---|"]
    for r in s.itertuples():
        note = str(r.note).replace("|", "/").replace("\n", " ")
        L.append(f"| {r.attempt_id} | {r.label} | {r.pred} | {r.p_success:.3f} | {r.kind} | {r.category} | {note} |")
    L += ["", "## Proposed improvements (not implemented or rescored for the midterm)", ""]
    if imp:
        for i, t in enumerate(imp["items"], 1): L.append(f"{i}. **Category: {t['category']}.** {t['text']}")
    else:
        L.append("Not written yet.")
    (out / "error_review.md").write_text("\n".join(L) + "\n")
    print(f"reviewed {len(done)}/{len(s)}; improvements: {len(imp['items']) if imp else 0}; wrote {out/'error_review.md'}")


PAGE = r"""<!doctype html><html><head><meta charset=utf-8><title>GRIP error review</title><style>
body{background:#111;color:#ddd;font:15px system-ui,sans-serif;margin:0;padding:12px}
#wrap{display:flex;gap:16px;flex-wrap:wrap} video{width:900px;max-width:100%;background:#000}
#side{max-width:440px;flex:1;min-width:300px} h3{margin:6px 0} .row{margin:8px 0}
button{background:#333;color:#eee;border:1px solid #666;border-radius:4px;padding:6px 10px;margin:2px;cursor:pointer;font-size:14px;text-align:left}
.cat{display:block;width:100%} .cat.sel{background:#264f78;border-color:#9cf}
#facts b{color:#fff} #saved{color:#9f9;min-height:1.3em;font-weight:bold} #prog{color:#9cf}
textarea,select,input{background:#222;color:#eee;border:1px solid #555;width:100%;box-sizing:border-box;font:14px system-ui}
.k{font-family:monospace;color:#fc6;margin-right:6px} .wrong{color:#fc6} #imp{display:none;max-width:800px}
</style></head><body>
<div id=main><div id=wrap><div><video id=v controls autoplay muted loop playsinline></video>
<div class=row><button onclick="v.playbackRate=0.5">0.5x</button><button onclick="v.playbackRate=1">1x</button><button onclick="v.currentTime=0;v.play()">Replay</button>
<span style="color:#888"> big = front camera2 · top-right = overhead · bottom-right = wrist · yellow border = t0 (model input) · red border = close</span></div></div>
<div id=side><div id=prog></div><h3 id=aid></h3><div id=facts></div>
<div class=row><b>What best explains this clip?</b> Choose what you actually see. For correct predictions, choose what describes the clip.</div>
<div id=cats></div>
<div class=row>Note (optional)<textarea id=note rows=2></textarea></div>
<div class=row><button onclick="save(true)"><b>Enter</b> save and next</button><button onclick="go(i-1)">← previous</button><button onclick="go(i+1)">skip →</button><button onclick="showImp()">Improvements</button></div>
<div id=saved></div></div></div></div>
<div id=imp><h3>Proposed improvements</h3>
<p>Write at least 2. Each must relate to a category that appears in your review. These are proposals for the final report, and won't be implemented or rescored for the midterm.</p>
<div id=impf></div><button onclick="saveImp()"><b>Save improvements</b></button><button onclick="hideImp()">Back to clips</button><div id=impsaved style="color:#9f9;font-weight:bold;margin-top:8px"></div></div>
<script>
const $=x=>document.getElementById(x),v=$('v');let S=[],CATS=[],A={},IMP=null,i=0,sel='';
function esc(t){const d=document.createElement('div');d.textContent=t;return d.innerHTML}
async function init(){const r=await (await fetch('/api/state',{cache:'no-store'})).json();S=r.sample;CATS=r.cats;A=r.answers;IMP=r.improvements;
 $('cats').innerHTML=CATS.map((c,n)=>`<button class=cat data-c="${esc(c)}" onclick="pick(this.dataset.c)"><span class=k>${n+1}</span>${esc(c)}</button>`).join('');
 let f=S.findIndex(s=>!A[s.attempt_id]);go(f<0?0:f)}
function pick(c){sel=c;document.querySelectorAll('.cat').forEach(b=>b.classList.toggle('sel',b.dataset.c==c));$('saved').textContent=''}
function go(n){if(n<0)n=0;if(n>=S.length){showImp();return}i=n;const s=S[i],a=A[s.attempt_id];
 const left=S.filter(x=>!A[x.attempt_id]).length;
 $('prog').textContent=`Clip ${i+1} of ${S.length} · ${S.length-left} saved`;$('aid').textContent=s.attempt_id;
 const w=s.kind=='error';
 $('facts').innerHTML=`True label: <b>${esc(s.label)}</b> · Predicted: <b>${esc(s.pred)}</b> (p=${s.p_success.toFixed(2)})<br><span class=${w?'wrong':''}>${w?'Model was WRONG':'Model was correct'}</span> · Set ${esc(s.set)} · Position ${esc(s.group)}`;
 v.src='/clip/'+s.anon;v.playbackRate=1;v.play().catch(()=>{});$('note').value=a?(a.note||''):'';pick(a?a.category:'');$('saved').textContent=a?'Saved earlier: '+a.category:''}
async function save(next){if(!sel){$('saved').textContent='Choose a category first.';return}const s=S[i],note=$('note').value;
 const r=await fetch('/api/answer',{method:'POST',body:JSON.stringify({attempt_id:s.attempt_id,category:sel,note})});
 if(!r.ok){$('saved').textContent='NOT SAVED. Tell Claude.';return}A[s.attempt_id]={category:sel,note};if(next)go(i+1);}
function showImp(){$('main').style.display='none';$('imp').style.display='block';v.pause();const used=[...new Set(Object.values(A).map(a=>a.category))];
 const it=(IMP&&IMP.items)||[];let h='';for(let n=0;n<3;n++){const t=it[n]||{category:'',text:''};
 h+=`<div class=row><b>Improvement ${n+1}${n==2?' (optional)':''}</b><select id=c${n}><option value="">related category</option>${used.map(c=>`<option ${c==t.category?'selected':''}>${esc(c)}</option>`).join('')}</select><textarea id=t${n} rows=3>${esc(t.text)}</textarea></div>`}
 $('impf').innerHTML=h;$('impsaved').textContent=`${Object.keys(A).length} of ${S.length} clips saved`}
function hideImp(){$('imp').style.display='none';$('main').style.display='block';v.play().catch(()=>{})}
async function saveImp(){const items=[0,1,2].map(n=>({category:$('c'+n).value,text:$('t'+n).value.trim()})).filter(x=>x.text);
 if(items.length<2||items.some(x=>!x.category)){$('impsaved').textContent='Write at least 2, each with a category.';return}
 const r=await fetch('/api/improvements',{method:'POST',body:JSON.stringify({items})});
 if(r.ok){IMP={items};$('impsaved').textContent='Saved. Tell Claude you are done.'}else $('impsaved').textContent='NOT SAVED. Tell Claude.'}
document.addEventListener('keydown',e=>{if($('imp').style.display=='block'||['TEXTAREA','INPUT','SELECT'].includes(e.target.tagName))return;
 if(/^[1-8]$/.test(e.key)){pick(CATS[+e.key-1])}else if(e.key=='Enter'){e.preventDefault();save(true)}else if(e.key=='ArrowLeft')go(i-1);else if(e.key=='ArrowRight')go(i+1)});
init();
</script></body></html>"""


def serve(out, port):
    s = sample()
    ids = set(s.attempt_id); anons = set(s.anon)
    rec = s[["attempt_id", "anon", "set", "group", "label", "pred", "p_success", "kind"]].to_dict("records")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x): pass
        def send(self, code, body, ctype="application/json"):
            self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store"); self.end_headers(); self.wfile.write(body)
        def do_GET(self):
            if self.path == "/": return self.send(200, PAGE.encode(), "text/html; charset=utf-8")
            if self.path == "/api/state":
                ans, imp = load(out)
                return self.send(200, json.dumps(dict(sample=rec, cats=CATS, answers=ans, improvements=imp)).encode())
            if self.path.startswith("/clip/"):
                a = self.path.split("/")[-1]
                if a not in anons or not (CLIPS / f"{a}.mp4").exists(): return self.send(404, b"no", "text/plain")
                return self.send(200, (CLIPS / f"{a}.mp4").read_bytes(), "video/mp4")
            self.send(404, b"no", "text/plain")
        def do_POST(self):
            try: d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            except Exception: return self.send(400, b"bad", "text/plain")
            if self.path == "/api/answer":
                if d.get("attempt_id") not in ids or d.get("category") not in CATS: return self.send(400, b"bad", "text/plain")
                append(out, dict(kind="answer", attempt_id=d["attempt_id"], category=d["category"], note=str(d.get("note", ""))[:2000]))
                write(out); return self.send(200, b"{}")
            if self.path == "/api/improvements":
                it = d.get("items", [])
                if len(it) < 2 or any(x.get("category") not in CATS or not str(x.get("text", "")).strip() for x in it): return self.send(400, b"bad", "text/plain")
                append(out, dict(kind="improvements", items=[dict(category=x["category"], text=str(x["text"])[:4000]) for x in it]))
                write(out); return self.send(200, b"{}")
            self.send(404, b"no", "text/plain")

    print(f"GRIP error review on http://127.0.0.1:{port} ({len(s)} clips)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["serve", "write"])
    ap.add_argument("--port", type=int, default=8765); ap.add_argument("--out", type=Path, default=ROOT / "runs/core")
    a = ap.parse_args(); a.out.mkdir(parents=True, exist_ok=True)
    serve(a.out, a.port) if a.cmd == "serve" else write(a.out)
