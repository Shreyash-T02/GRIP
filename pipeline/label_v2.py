"""GRIP final-report labeling round v2 (complete hand labels). Local web app, 127.0.0.1 only.

Why a new tool: the midterm tool, log and labels stay frozen so the midterm results remain reproducible.

  serve [--port 8766]      one server for both annotators; each opens http://<host>/?k=<their key>
                           (keys in annotations/v2_keys.json, created on first run; requests without a valid key get 404)
  links                    print each annotator's link (uses the tunnel URL in annotations/v2_public_url.txt if present)

Two annotators (A = Shreyash, B = friend). Queues (seed 4672):
  * OVERLAP  200 random attempts labeled by BOTH (inter-annotator agreement)
  * RETEST   150 random attempts that A hand-labeled in the midterm, labeled again by A only (test-retest)
  * POOL     everything else, first come first served; a clip on screen is reserved for 15 min
  Personal clips (OVERLAP, RETEST) are interleaved with pool clips, so nobody can tell which is which.
  Adjudication (blind second look, A only) = mode "adjudicate" on attempts in annotations/v2_adjudicate_queue.csv
  status                   progress
  export                   annotations/labels_v2.csv (raw v2 labels + adjudication, one row per attempt)

Blindness
  * Clips get NEW anonymous ids (v0000...) in a fresh random order (seed 4672), so midterm clips cannot be
    recognised by number and repeats are mixed in with new clips.
  * The page shows only the clip and the rules: no set/policy, no midterm label, no gripper-rule label.
  * Adjudication shows the clip again WITHOUT saying which sources disagreed or what they said.
Same success rule as the midterm (protocol GRIP-FINAL-2 + clarification P1); new: fail sub-type.
Every keypress is appended to annotations/label_v2_log.jsonl (never rewritten).
"""
import argparse, json, os, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"
CLIPS = ANN / "clips"                       # midterm renders, reused unchanged (named by midterm anon)
LOG = ANN / "label_v2_log.jsonl"
ADJ_QUEUE = ANN / "v2_adjudicate_queue.csv"
SEED = 4672
OUT = ANN / "labels_v2.csv"; KEYS = ANN / "v2_keys.json"; PUBLIC = ANN / "v2_public_url.txt"
N_OVERLAP, N_RETEST, LEASE_S, EVERY = 200, 150, 900, 3
LEASES = {}
LOCK = threading.Lock()
FAIL_TYPES = {"m": "missed", "p": "pushed", "d": "dropped", "f": "other"}
EXCL = {"1": "not_attempt", "2": "occluded", "3": "truncated", "4": "early_release", "5": "ambiguous"}


def attempts():
    """Eligible attempts (not auto-excluded), with midterm anon (for the clip file) and new v2 anon."""
    a = pd.read_csv(ANN / "alkatt_attempts.csv").sort_values(["label_rank", "attempt_k"]).reset_index(drop=True)
    a["mid_anon"] = [f"c{i:04d}" for i in range(len(a))]           # identical to label_tool.attempts()
    a = a[~a.window_truncated & ~a.video_mismatch].reset_index(drop=True)
    a = a.iloc[np.random.default_rng(SEED).permutation(len(a))].reset_index(drop=True)
    a["anon"] = [f"v{i:04d}" for i in range(len(a))]
    return a


def events():
    if not LOG.exists(): return []
    return [json.loads(l) for l in LOG.read_text().splitlines() if l.strip()]


def log_event(ev):
    ev["ts"] = time.time(); ev["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with LOCK, open(LOG, "a") as f:
        f.write(json.dumps(ev) + "\n"); f.flush(); os.fsync(f.fileno())


def latest(mode, who=None):
    """{anon: last label event} for a mode, optionally only one annotator's."""
    out = {}
    for e in events():
        if e.get("mode") == mode and e.get("kind") == "label" and (who is None or e.get("who") == who): out[e["anon"]] = e
    return out


def active_minutes(mode, who=None):
    ts = sorted(e["ts"] for e in events() if e.get("mode") == mode and e.get("kind") == "label" and (who is None or e.get("who") == who))
    return sum(min(b - a, 180) for a, b in zip(ts, ts[1:])) / 60 if len(ts) > 1 else 0.0


def adj_ids(a):
    if not ADJ_QUEUE.exists(): return []
    ids = set(pd.read_csv(ADJ_QUEUE).attempt_id)
    q = a[a.attempt_id.isin(ids)].anon.tolist()
    return list(np.random.default_rng(SEED + 1).permutation(q)) if q else []


def queues(a):
    rng = np.random.default_rng(SEED + 2)
    mid = pd.read_csv(ANN / "labels_initial.csv"); mid = set(mid[mid.source == "human"].attempt_id)
    overlap = list(rng.choice(a.anon, N_OVERLAP, replace=False))
    cand = [x for x, aid in zip(a.anon, a.attempt_id) if aid in mid and x not in set(overlap)]
    retest = list(rng.choice(cand, N_RETEST, replace=False))
    personal = {"A": set(overlap) | set(retest), "B": set(overlap)}
    pool = [x for x in a.anon if x not in personal["A"]]          # a.anon is already in random order
    return dict(overlap=overlap, retest=retest, personal=personal, pool=pool)


def next_item(mode, a, who, Q):
    now = time.time()
    with LOCK:
        for k in [k for k, (w, t) in LEASES.items() if now - t > LEASE_S]: LEASES.pop(k)
        if mode == "adjudicate":
            done = latest(mode); q = adj_ids(a); pend = [x for x in q if x not in done]
            info = dict(done=len(done), total=len(q), minutes=round(active_minutes(mode), 1))
            return (pend[0] if pend else None), info
        mine, everyone = latest(mode, who), latest(mode)
        leased_by_other = {k for k, (w, t) in LEASES.items() if w != who}
        own = [x for x in a.anon if x in Q["personal"][who] and x not in mine]
        off = ANN / "v2_offline_B.csv"                               # clips reserved for B's offline kit
        offline = set(pd.read_csv(off).anon) if off.exists() else set()
        if who == "B" and offline: own = [x for x in own if x not in offline]   # B labels those offline
        pool = [x for x in Q["pool"] if x not in everyone and x not in leased_by_other and x not in offline]
        my_lease = [k for k, (w, t) in LEASES.items() if w == who and k not in mine]
        if my_lease: nxt = my_lease[0]                              # page reloaded: same clip again
        elif own and (not pool or len(mine) % EVERY == EVERY - 1): nxt = own[0]
        elif pool: nxt = pool[0]
        else: nxt = own[0] if own else None
        if nxt: LEASES[nxt] = (who, now)
        remaining = len(own) + len([x for x in Q["pool"] if x not in everyone and x not in offline])
        info = dict(done=len(mine), total=len(mine) + remaining, minutes=round(active_minutes(mode, who), 1),
                    team_done=len({x for x in Q["pool"] if x in everyone} | set(mine)))
        if not nxt: info["msg"] = "All done - nothing left for you. Thank you!"
        return nxt, info


def keys():
    if not KEYS.exists():
        import secrets
        KEYS.write_text(json.dumps({secrets.token_urlsafe(16): "A", secrets.token_urlsafe(16): "B"}, indent=1))
        os.chmod(KEYS, 0o600)
    return json.loads(KEYS.read_text())


def links():
    base = PUBLIC.read_text().strip() if PUBLIC.exists() else "http://localhost:8766"
    for k, w in keys().items(): print(f"{w}: {base}/?k={k}")


PAGE = r"""<!doctype html><html><head><meta charset=utf-8><title>GRIP labeling v2</title><style>
body{background:#111;color:#ddd;font:15px system-ui,sans-serif;margin:0;padding:12px}
#wrap{display:flex;gap:16px;flex-wrap:wrap} video{width:960px;max-width:100%;background:#000}
.k{display:inline-block;border:1px solid #666;border-radius:4px;padding:1px 6px;margin:0 2px;background:#222;font-family:monospace}
#rules{max-width:430px;line-height:1.35} h3{margin:6px 0}
button{background:#333;color:#eee;border:1px solid #666;border-radius:4px;padding:6px 10px;margin:2px;cursor:pointer;font-size:14px}
button:disabled{opacity:.35;cursor:not-allowed} .grp{margin-top:8px}
.step{margin-top:10px;padding:8px;border:2px solid #333;border-radius:6px} .step.on{border-color:#fc6} .step.done{border-color:#2a2}
</style></head><body>
<div id=prog style="font-size:20px;font-weight:bold;color:#9cf"></div>
<div id=banner style="font-size:18px;font-weight:bold;min-height:1.4em;color:#6f6"></div>
<div id=msg style="color:#fc6;font-weight:bold;min-height:1.2em"></div>
<div id=wrap><div>
<video id=v controls loop muted playsinline></video>
<div>speed: <button onclick="sp(.25)">0.25x</button><button onclick="sp(.5)">0.5x</button><button onclick="sp(1)">1x</button>
 &nbsp; <span class=k>space</span> play/pause <span class=k>,</span>/<span class=k>.</span> frame step <span class=k>Backspace</span> previous clip</div>
<div class=step id=st2 style="border-color:#fc6">Label the <b style="color:#f55">RED-border</b> close:
<div class=grp><button class=lb onclick="lab('success')"><b>S</b> success</button></div>
<div class=grp>fail: <button class=lb onclick="lab('fail','','missed')"><b>M</b> missed</button><button class=lb onclick="lab('fail','','pushed')"><b>P</b> pushed / knocked</button>
<button class=lb onclick="lab('fail','','dropped')"><b>D</b> dropped / slipped</button><button class=lb onclick="lab('fail','','other')"><b>F</b> other fail</button></div>
<div class=grp>exclude: <button class=lb onclick="lab('exclude','not_attempt')">1 not_attempt</button><button class=lb onclick="lab('exclude','occluded')">2 occluded</button>
<button class=lb onclick="lab('exclude','truncated')">3 truncated</button><button class=lb onclick="lab('exclude','early_release')">4 early_release</button>
<button class=lb onclick="lab('exclude','ambiguous')">5 ambiguous</button></div></div>
<div style="margin-top:8px">note (optional; Enter when done): <input id=note size=50 style="background:#222;color:#eee;border:1px solid #555"></div>
<div id=status style="color:#777;font-size:12px;margin-top:8px"></div>
</div>
<div id=rules><h3>Rules (same as midterm)</h3>
<b>Video:</b> big = front camera2; top-right = overhead camera1; bottom-right = wrist camera3.
Yellow border = t0. Red border = t_close (commanded close). Red bar = 4 s outcome window.<br><br>
<b>S success</b>: the cube visibly <u>clears the table</u> between the fingers and stays held <u>continuously &ge; 1.0 s</u> inside the red window.<br><br>
<b>Fail</b> = a real attempt at the cube that does not meet that, with enough of the window visible. Pick the type:<br>
<span class=k>M</span> <b>missed</b>: the fingers close without getting the cube between them.<br>
<span class=k>P</span> <b>pushed</b>: the gripper knocks / pushes / tips the cube instead of grasping it.<br>
<span class=k>D</span> <b>dropped</b>: the cube was between the fingers but slipped, fell, or never cleared the table / was held &lt; 1 s.<br>
<span class=k>F</span> <b>other</b>: any other fail (add a note if you can).<br>
<b>Miss then retry</b> inside the window: <u>this</u> close is a fail.<br><br>
<b>Exclude</b>: <span class=k>1</span> not_attempt (close at rest / after the drop / not aimed at the cube) &middot; <span class=k>2</span> occluded &middot;
<span class=k>3</span> truncated (only if the video itself ends before the red bar is full) &middot; <span class=k>4</span> early_release (lifted, then deliberately released over the bowl before 1 s) &middot;
<span class=k>5</span> ambiguous.<br><br>Judge only the red-border close. Unsure between success and fail &rarr; <span class=k>5</span>.
<div id=adjnote style="color:#fc6;margin-top:10px"></div></div></div>
<script>
const MODE="__MODE__", K=(new URLSearchParams(location.search).get('k')||'')+'&mode='+MODE; let cur=null, hist=[], watched=false, maxT=0, busy=false, shownAt=0;
const v=document.getElementById('v'), $=id=>document.getElementById(id);
if(MODE=='adjudicate') $('adjnote').textContent='SECOND LOOK: these clips need a careful second judgement. Use 0.25x and frame-step around the close.';
function sp(r){v.playbackRate=r; document.activeElement.blur()}
function msg(t){$('msg').textContent=t||''}
function refresh(){ document.querySelectorAll('.lb').forEach(b=>b.disabled=!cur||busy) }
v.addEventListener('timeupdate',()=>{ maxT=Math.max(maxT,v.currentTime||0) });
async function load(anon){
  busy=true; cur=null; refresh();
  const r=await (await fetch('/api/next?k='+K+(anon?('&anon='+anon):''))).json(); const i=r.info||{};
  $('prog').textContent=`${i.who?('Annotator '+i.who+' · '):''}${i.done} labeled by you · about ${Math.max(0,i.total-i.done)} left · ${i.minutes} active min`;
  msg(i.msg||''); watched=false; maxT=0; $('note').value='';
  if(!r.anon){v.removeAttribute('src'); v.load(); busy=false; refresh(); return}
  $('status').textContent='clip '+r.anon;
  const b=await (await fetch('/clip/'+r.anon+'?k='+K)).blob(); v.src=URL.createObjectURL(b); v.playbackRate=.5; v.play().catch(()=>{});
  cur=r.anon; busy=false; shownAt=performance.now(); refresh();
}
async function lab(label,reason='',ftype=''){
  document.activeElement.blur(); if(!cur||busy)return;
  if(performance.now()-shownAt<400)return;   // stops a double key press labeling the next clip unseen
  busy=true; refresh(); const done=cur, name=label+(reason?' / '+reason:'')+(ftype?' / '+ftype:'');
  const res=await fetch('/api/label?k='+K,{method:'POST',body:JSON.stringify({anon:cur,label,reason,fail_type:ftype,note:$('note').value,
    view_ms:Math.round(performance.now()-shownAt),video_t:Math.max(maxT,v.currentTime||0)})});
  if(!res.ok){busy=false; msg('SAVE FAILED ('+res.status+') - tell Claude'); refresh(); return}
  hist.push(done); $('banner').textContent='✔ Saved '+done+': '+name.toUpperCase()+'  (Backspace to redo)';
  setTimeout(()=>{ if($('banner').textContent.includes(done)) $('banner').textContent='' },4000); load();
}
$('note').addEventListener('keydown',e=>{ if(e.key=='Enter'||e.key=='Escape'){e.preventDefault(); $('note').blur()} });
document.addEventListener('keydown',e=>{
  if(e.target.tagName=='INPUT'||e.repeat)return; const k=e.key.toLowerCase();
  if(k==' '){e.preventDefault(); v.paused?v.play():v.pause()}
  else if(k==','){v.pause(); v.currentTime=Math.max(0,v.currentTime-1/30)}
  else if(k=='.'){v.pause(); v.currentTime=Math.min(v.duration||1e9,v.currentTime+1/30)}
  else if(k=='s')lab('success');
  else if('mpdf'.includes(k)&&k.length==1)lab('fail','',{m:'missed',p:'pushed',d:'dropped',f:'other'}[k]);
  else if('12345'.includes(k)&&k.length==1)lab('exclude',{1:'not_attempt',2:'occluded',3:'truncated',4:'early_release',5:'ambiguous'}[k]);
  else if(k=='backspace'&&hist.length&&!busy){e.preventDefault(); load(hist.pop())}
});
document.querySelectorAll('button').forEach(b=>b.addEventListener('mouseup',()=>b.blur()));
load();
</script></body></html>"""


def make_handler(a):
    rows = a.set_index("anon"); session = f"s-{int(time.time())}"; Q = queues(a); K = keys()
    log_event(dict(kind="start", session=session))
    from urllib.parse import urlparse, parse_qs

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x): pass

        def send(self, code, body, ctype):
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers()
            self.wfile.write(body)

        def auth(self):
            u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
            who = K.get(q.get("k", ""))
            mode = "adjudicate" if (who == "A" and q.get("mode") == "adjudicate") else "label"
            return u.path, q, who, mode

        def do_GET(self):
            path, q, who, mode = self.auth()
            if not who: return self.send(404, b"not found", "text/plain")
            if path == "/": return self.send(200, PAGE.replace("__MODE__", mode).encode(), "text/html; charset=utf-8")
            if path == "/api/next":
                if q.get("anon") in rows.index:
                    anon = q["anon"]; info = dict(msg="re-labeling a previous clip (your last label counts)", done=len(latest(mode, who)), total=0,
                                                  minutes=round(active_minutes(mode, who), 1))
                else: anon, info = next_item(mode, a, who, Q)
                info["who"] = who
                return self.send(200, json.dumps(dict(anon=anon, info=info)).encode(), "application/json")
            if path.startswith("/clip/"):
                anon = path.split("/")[-1]
                if anon not in rows.index: return self.send(404, b"no", "text/plain")
                return self.send(200, (CLIPS / f"{rows.loc[anon, 'mid_anon']}.mp4").read_bytes(), "video/mp4")
            self.send(404, b"no", "text/plain")

        def do_POST(self):
            path, q, who, mode = self.auth()
            if not who or path != "/api/label": return self.send(404, b"not found", "text/plain")
            d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            anon = d.get("anon")
            ok = anon in rows.index and (
                (d["label"] == "success" and not d.get("reason") and not d.get("fail_type")) or
                (d["label"] == "fail" and d.get("fail_type") in FAIL_TYPES.values()) or
                (d["label"] == "exclude" and d.get("reason") in EXCL.values()))
            if not ok: return self.send(400, b"bad label", "text/plain")
            log_event(dict(kind="label", mode=mode, who=who, session=session, anon=anon, attempt_id=rows.loc[anon, "attempt_id"],
                           label=d["label"], reason=d.get("reason", ""), fail_type=d.get("fail_type", ""), note=d.get("note", ""),
                           view_ms=d.get("view_ms"), video_t=d.get("video_t")))
            with LOCK: LEASES.pop(anon, None)
            return self.send(200, b"{}", "application/json")
    return H


def lab_str(e):
    return "" if e is None else e["label"] + ("/" + e["reason"] if e.get("reason") else "") + ("/" + e["fail_type"] if e.get("fail_type") else "")


def export():
    """One row per attempt: A's and B's last label, the adjudication, and the combined label.
    combined = adjudication if present; else the single label; else (both labeled) their label if they agree on
    success/fail/exclude, otherwise 'disagree' (goes to the adjudication queue)."""
    a = attempts(); Q = queues(a)
    la, lb, adj = latest("label", "A"), latest("label", "B"), latest("adjudicate")
    rows = []
    for r in a.itertuples():
        ea, eb, ej = la.get(r.anon), lb.get(r.anon), adj.get(r.anon)
        d = dict(anon=r.anon, attempt_id=r.attempt_id, set=r.set, episode_index=r.episode_index, attempt_k=r.attempt_k, group=r.group,
                 queue="overlap" if r.anon in Q["overlap"] else "retest" if r.anon in Q["retest"] else "pool",
                 label_A=lab_str(ea), label_B=lab_str(eb), label_adj=lab_str(ej))
        cls = [e["label"] for e in (ea, eb) if e]
        if ej: src, e = "adjudicated", ej
        elif len(cls) == 2 and cls[0] == cls[1]: src, e = "agree", ea
        elif len(cls) == 2: src, e = "disagree", None
        elif cls: src, e = ("A" if ea else "B"), (ea or eb)
        else: src, e = "unlabeled", None
        d.update(source=src, label=e["label"] if e else "", reason=e.get("reason", "") if e else "", fail_type=e.get("fail_type", "") if e else "")
        rows.append(d)
    out = pd.DataFrame(rows); out.to_csv(OUT, index=False)
    print("labels_v2.csv:", out.source.value_counts().to_dict(), "|", out.label.value_counts().to_dict())


def status():
    a = attempts(); Q = queues(a); every = latest("label")
    for w in ("A", "B"):
        m = latest("label", w)
        print(f"annotator {w}: {len(m)} labeled, {active_minutes('label', w):.1f} active min,",
              pd.Series([lab_str(e) for e in m.values()]).value_counts().head(8).to_dict() if m else "")
    print(f"pool {sum(x in every for x in Q['pool'])}/{len(Q['pool'])} | overlap both-done "
          f"{sum(x in latest('label', 'A') and x in latest('label', 'B') for x in Q['overlap'])}/{len(Q['overlap'])} | "
          f"retest {sum(x in latest('label', 'A') for x in Q['retest'])}/{len(Q['retest'])} | adjudicated {len(latest('adjudicate'))}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["serve", "status", "export", "links"])
    ap.add_argument("--port", type=int, default=8766)
    x = ap.parse_args()
    if x.cmd == "serve":
        srv = ThreadingHTTPServer(("127.0.0.1", x.port), make_handler(attempts()))
        print(f"GRIP labeling v2 on http://localhost:{x.port}  (Ctrl-C to stop; every label is saved immediately)", flush=True)
        srv.serve_forever()
    elif x.cmd == "export": export()
    elif x.cmd == "links": links()
    else: status()
