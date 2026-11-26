"""GRIP blind labeling tool (FINAL-2 §5, EXEC-1 Phases C/D). Local web app, bound to 127.0.0.1 only.

Subcommands
  prerender [--n N]        render clips for the first N human-labelable attempts in label order (4 procs, nice)
  serve --mode M [--port]  M in {pilot, label, recheck, adjudicate}; open http://localhost:8765
  freeze                   mark protocol.json frozen (after pilot + any one-time change)
  export                   write labels_pilot.csv / labels_initial.csv / relabel_audit.csv / labels_final.csv
  status                   counts so far

Blindness: the page shows only an anonymous clip number, the video (3 cameras) and the rules.
No set/policy name, no attempt count, no aperture heuristic. Every keypress is appended to label_log.jsonl.
Automatic exclusions (no human needed, by frozen rule): window_truncated -> truncated, video_mismatch -> video_mismatch.
"""
import argparse, hashlib, json, os, sys, threading, time
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
ROOT = Path.home() / "grip"
ANN = ROOT / "annotations"; CLIPS = ANN / "clips"; LOG = ANN / "label_log.jsonl"
PROTO = ROOT / "splits/protocol.json"
FPS = 30
BUDGET_MIN = 90
REASONS = {"1": "not_attempt", "2": "occluded", "3": "truncated", "4": "early_release", "5": "ambiguous"}
LOCK = threading.Lock()


# ---------------------------------------------------------------- data
def attempts():
    a = pd.read_csv(ANN / "alkatt_attempts.csv").sort_values(["label_rank", "attempt_k"]).reset_index(drop=True)
    a["anon"] = [f"c{i:04d}" for i in range(len(a))]
    a["auto_reason"] = np.where(a.video_mismatch, "video_mismatch", np.where(a.window_truncated, "truncated", ""))
    return a


def events():
    if not LOG.exists(): return []
    return [json.loads(l) for l in LOG.read_text().splitlines() if l.strip()]


def log_event(ev):
    ev["ts"] = time.time(); ev["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with LOCK, open(LOG, "a") as f:
        f.write(json.dumps(ev) + "\n"); f.flush(); os.fsync(f.fileno())


def mode_events(mode):
    ev = [e for e in events() if e.get("mode") == mode]
    r = [i for i, e in enumerate(ev) if e.get("kind") == "reset"]
    return ev[r[-1] + 1:] if r else ev


def latest(mode):
    out = {}
    for e in mode_events(mode):
        if e.get("mode") == mode and e.get("kind") == "label": out[e["anon"]] = e
    return out


def active_minutes(mode):
    ts = sorted(e["ts"] for e in mode_events(mode) if e.get("kind") in ("label", "start"))
    return sum(min(b - a, 180) for a, b in zip(ts, ts[1:])) / 60 if len(ts) > 1 else 0.0


# ---------------------------------------------------------------- clips
def clip_path(anon): return CLIPS / f"{anon}.mp4"


def render(row):
    """camera2 big (640x480) left; camera1 + camera3 stacked (320x240) right. Overlay: time relative to t_close only."""
    import av, grip_video as g
    from PIL import Image, ImageDraw
    out = clip_path(row["anon"])
    if out.exists(): return row["anon"]
    t0, tc, n = int(row["t0"]), int(row["t_close"]), int(row["ep_len"])
    f0, f1 = max(0, t0 - 15), min(n - 1, tc + 4 * FPS + 15)
    fr = {c: g.clip(row["set"], c, int(row["episode_index"]), f0, f1) for c in ("camera2", "camera1", "camera3")}
    tmp = out.with_suffix(".tmp.mp4")
    with av.open(str(tmp), "w") as o:
        st = o.add_stream("libx264", rate=FPS); st.width, st.height, st.pix_fmt = 960, 480, "yuv420p"
        st.options = {"crf": "23", "preset": "veryfast", "g": "15"}
        for f in range(f0, f1 + 1):
            im = Image.new("RGB", (960, 480))
            im.paste(Image.fromarray(fr["camera2"][f]).resize((640, 480)), (0, 0))
            im.paste(Image.fromarray(fr["camera1"][f]).resize((320, 240)), (640, 0))
            im.paste(Image.fromarray(fr["camera3"][f]).resize((320, 240)), (640, 240))
            d = ImageDraw.Draw(im)
            rel = (f - tc) / FPS
            if f < t0: tag, col = "before t0", (150, 150, 150)
            elif f < tc: tag, col = "PRE-GRASP", (80, 160, 255)
            elif f <= tc + 4 * FPS: tag, col = "OUTCOME WINDOW", (255, 80, 80)
            else: tag, col = "after window", (150, 150, 150)
            d.rectangle((0, 0, 330, 22), fill=(0, 0, 0)); d.text((6, 5), f"t = {rel:+.2f} s   {tag}", fill=col)
            if f == t0: d.rectangle((0, 0, 639, 479), outline=(255, 255, 0), width=6)
            if f == tc: d.rectangle((0, 0, 639, 479), outline=(255, 0, 0), width=6)
            # window progress bar along the bottom of camera2
            if tc <= f <= tc + 4 * FPS:
                d.rectangle((0, 472, int(640 * (f - tc) / (4 * FPS)), 479), fill=(255, 80, 80))
            for p in st.encode(av.VideoFrame.from_image(im)): o.mux(p)
        for p in st.encode(): o.mux(p)
    tmp.rename(out)
    return row["anon"]


def human_queue(a):
    return a[a.auto_reason == ""]


def prerender(n, procs=4):
    os.nice(10); CLIPS.mkdir(parents=True, exist_ok=True)
    q = human_queue(attempts()).head(n)
    todo = [r for r in q.to_dict("records") if not clip_path(r["anon"]).exists()]
    t = time.time()
    with Pool(procs, initializer=lambda: os.environ.update(OMP_NUM_THREADS="2")) as p:
        for i, anon in enumerate(p.imap(render, todo), 1):
            if i % 25 == 0 or i == len(todo): print(f"{i}/{len(todo)} rendered, {(time.time() - t) / i:.2f}s/clip", flush=True)


# ---------------------------------------------------------------- queues per mode
def episode_key(r): return (r["set"], int(r["episode_index"]))


def pilot_queue(a):
    h = human_queue(a); eps, n = [], 0
    for k, grp in h.groupby("label_rank", sort=True):
        eps.append(k); n += len(grp)
        if n >= 10: break
    return h[h.label_rank.isin(eps)]


def recheck_sample(a):
    lab = latest("label")
    ids = sorted(lab)
    n = min(len(ids), max(15, int(np.ceil(0.10 * len(ids)))))
    rng = np.random.default_rng(467)
    return list(rng.choice(ids, n, replace=False)) if ids else []


def review_cutoff_ts():
    """Amendment A2: time of the first not_attempt label; 'not aimed at the cube' was only applied from here on."""
    ts = [e["ts"] for e in latest("label").values() if e.get("reason") == "not_attempt"]
    return min(ts) if ts else None


def review_ids():
    """A2 review queue: 'fail' labels saved before the cutoff, in their own shuffled order (seed 4671)."""
    cut = review_cutoff_ts()
    if cut is None: return []
    ids = sorted(k for k, e in latest("label").items() if e["label"] == "fail" and e["ts"] < cut)
    return list(np.random.default_rng(4671).permutation(ids)) if ids else []


def effective_labels():
    """Initial labels with A2 review results applied. label_log entries are never rewritten."""
    out = {k: dict(e) for k, e in latest("label").items()}
    for k, e in latest("review").items():
        if e["label"] == "exclude" and k in out:
            out[k].update(label="exclude", reason=e.get("reason", "not_attempt"), reviewed="A2")
    return out


def disagreements():
    lab, re = effective_labels(), latest("recheck")
    return [k for k in re if k in lab and (lab[k]["label"], lab[k].get("reason", "")) != (re[k]["label"], re[k].get("reason", ""))]


def next_item(mode, a):
    rows = a.set_index("anon")
    if mode == "pilot":
        done = latest("pilot"); q = [x for x in pilot_queue(a).anon if x not in done]
        return (q[0] if q else None), dict(done=len(done), total=len(pilot_queue(a)))
    if mode == "label":
        proto = json.loads(PROTO.read_text())
        if not proto.get("status", "").startswith("frozen"):
            return None, dict(error="protocol not frozen - run the pilot, then `label_tool.py freeze`")
        done = latest("label"); h = human_queue(a)
        mins = active_minutes("label")
        pending = [x for x in h.anon if x not in done]
        if not pending: return None, dict(done=len(done), minutes=mins, msg="all attempts labeled")
        if mins >= BUDGET_MIN:
            # finish the current episode only
            if done:
                last = max(done.values(), key=lambda e: e["ts"])["anon"]
                ek = episode_key(rows.loc[last])
                same = [x for x in pending if episode_key(rows.loc[x]) == ek]
                if same: return same[0], dict(done=len(done), minutes=mins, msg="budget reached: finishing this episode")
            return None, dict(done=len(done), minutes=mins, msg="90-minute budget reached and episode finished. Stop here.")
        return pending[0], dict(done=len(done), minutes=mins)
    if mode == "recheck":
        done = latest("recheck"); s = recheck_sample(a)
        # different order than labeling
        order = list(np.random.default_rng(4670).permutation(s))
        q = [x for x in order if x not in done]
        return (q[0] if q else None), dict(done=len(done), total=len(s))
    if mode == "adjudicate":
        done = latest("adjudicate"); d = disagreements(); q = [x for x in d if x not in done]
        return (q[0] if q else None), dict(done=len(done), total=len(d))
    if mode == "review":
        done = latest("review"); s = review_ids(); q = [x for x in s if x not in done]
        return (q[0] if q else None), dict(done=len(done), total=len(s))


# ---------------------------------------------------------------- web
PAGE = r"""<!doctype html><html><head><meta charset=utf-8><title>GRIP labeling</title><style>
body{background:#111;color:#ddd;font:15px system-ui,sans-serif;margin:0;padding:12px}
#wrap{display:flex;gap:16px;flex-wrap:wrap} video{width:960px;max-width:100%;background:#000}
.k{display:inline-block;border:1px solid #666;border-radius:4px;padding:1px 6px;margin:0 2px;background:#222;font-family:monospace}
#rules{max-width:420px} h3{margin:6px 0} #status{color:#9cf} #msg{color:#fc6;font-weight:bold;min-height:1.2em}
button{background:#333;color:#eee;border:1px solid #666;border-radius:4px;padding:6px 10px;margin:2px;cursor:pointer;font-size:14px}
#adj{color:#fc6} 
.step{margin-top:10px;padding:8px;border:2px solid #333;border-radius:6px;opacity:.45}
.step.on{border-color:#fc6;opacity:1} .step.done{border-color:#2a2;opacity:1}
button:disabled{opacity:.35;cursor:not-allowed} .sel{background:#2a2 !important;border-color:#6f6 !important}
</style></head><body>
<div id=prog style="font-size:20px;font-weight:bold;color:#9cf"></div>
<div id=banner style="font-size:18px;font-weight:bold;min-height:1.4em;color:#6f6"></div>
<div id=msg style="color:#fc6;font-weight:bold;min-height:1.2em"></div>
<div id=wrap><div>
<video id=v controls loop muted playsinline></video>
<div>speed: <button class=sp onclick="sp(.25)">0.25x</button><button class=sp onclick="sp(.5)">0.5x</button><button class=sp onclick="sp(1)">1x</button>
 &nbsp; <span class=k>space</span> play/pause <span class=k>,</span>/<span class=k>.</span> frame step <span class=k>Backspace</span> previous clip</div>
<div class=step id=st1><b>STEP 1</b> &mdash; watch the whole clip (at least once to the end). <span id=st1s></span></div>
<div class=step id=st0><b>STEP 2</b> &mdash; at the <b style="color:#fd3">YELLOW-border</b> frame, has the gripper NOT yet touched/moved the cube?<br>
 <button id=t0y class=t0b onclick="t0(true)"><b>Y</b> &nbsp;yes, not touching yet</button>
 <button id=t0n class=t0b onclick="t0(false)"><b>N</b> &nbsp;no, already touching</button></div>
<div class=step id=st2><b id=st2h>STEP 3</b> &mdash; label the <b style="color:#f55">RED-border</b> close:<br>
<button class=lb onclick="lab('success')"><b>S</b> success</button><button class=lb onclick="lab('fail')"><b>F</b> fail</button>
<button class=lb onclick="lab('exclude','not_attempt')">1 not_attempt</button><button class=lb onclick="lab('exclude','occluded')">2 occluded</button>
<button class=lb onclick="lab('exclude','truncated')">3 truncated</button><button class=lb onclick="lab('exclude','early_release')">4 early_release</button>
<button class=lb onclick="lab('exclude','ambiguous')">5 ambiguous</button></div>
<div class=step id=strev style="display:none"><b>Is the RED-border close a real attempt at the cube?</b> Answer any time, no need to finish the clip.<br>
<button class=rv onclick="lab('keep')"><b>K</b> &nbsp;real attempt (aimed at the cube; missed or pushed it counts)</button>
<button class=rv onclick="lab('exclude','not_attempt')"><b>1</b> &nbsp;not_attempt</button></div>
<div id=adj></div>
<div style="margin-top:8px">note (optional; press Enter when done typing): <input id=note size=50 style="background:#222;color:#eee;border:1px solid #555"></div>
<div id=status style="color:#777;font-size:12px;margin-top:8px"></div>
</div>
<div id=rules><h3>Rules (frozen)</h3>
<b>Video:</b> big = front camera2; top-right = overhead camera1; bottom-right = wrist camera3.
Yellow border = t0 (model input frame). Red border = t_close (commanded close). Red bar = 4 s outcome window.<br><br>
<b>S success</b>: the cube visibly <u>clears the table</u> between the fingers and stays held <u>continuously ≥ 1.0 s</u> inside the red window.<br>
<b>F fail</b>: a real grasp attempt that does not meet that (missed, pushed, slipped, dropped before 1 s), and enough of the window is visible to judge.<br>
<b>Miss then retry:</b> if the robot misses and re-opens / tries again inside the window, <u>this</u> close is <b>F</b>.<br>
<b>Exclude</b>: <span class=k>1</span> not_attempt (close at rest / after the drop / not aimed at the cube) ·
<span class=k>2</span> occluded · <span class=k>3</span> truncated (only if the <u>video itself ends</u> before the red bar is full) · <span class=k>4</span> early_release (lifted then deliberately released over the bowl before 1 s) ·
<span class=k>5</span> ambiguous.<br><br>
Judge only this close (the red-border one). Ignore what happens after the window. When unsure between S and F, use 5.
</div></div>
<script>
const MODE="__MODE__"; let cur=null, hist=[], t0ans=null, watched=false, maxT=0, busy=false;
const v=document.getElementById('v'), $=id=>document.getElementById(id);
const NEED_T0=(MODE=='pilot'), REVIEW=(MODE=='review'), LOCK_MS=400; let shownAt=0;
if(REVIEW){ $('rules').innerHTML='<h3>Review rule (amendment A2)</h3><b>Video:</b> big = front camera2; top-right = overhead camera1; bottom-right = wrist camera3. Red border = t_close (commanded close).<br><br>'
 +'<span class=k>1</span> <b>not_attempt</b>: the gripper closes at rest, after the drop, or clearly away from the cube.<br><br>'
 +'<span class=k>K</span> <b>real attempt</b>: it was aiming for the cube and missed or pushed it.<br><br>Judge only the red-border close.'; }
function sp(r){v.playbackRate=r; document.activeElement.blur()}
function msg(t){$('msg').textContent=t||''}
function refresh(){
  if(REVIEW){ ['st1','st0','st2'].forEach(i=>$(i).style.display='none'); $('strev').style.display='block'; $('strev').className='step on';
    document.querySelectorAll('.rv').forEach(b=>b.disabled=!cur||busy); return }
  const ok1=watched, ok0=!NEED_T0||t0ans!==null;
  $('st1').className='step '+(ok1?'done':'on');
  $('st1s').textContent=ok1?'✔ watched':'(label buttons unlock when the video reaches the end; you can also drag the slider to the end)';
  $('st0').style.display=NEED_T0?'block':'none';
  $('st0').className='step '+(!ok1?'':(ok0?'done':'on'));
  document.querySelectorAll('.t0b').forEach(b=>b.disabled=!cur||!ok1||busy);
  $('t0y').classList.toggle('sel',t0ans===true); $('t0n').classList.toggle('sel',t0ans===false);
  $('st2h').textContent=NEED_T0?'STEP 3':'STEP 2';
  $('st2').className='step '+((ok1&&ok0)?'on':'');
  document.querySelectorAll('.lb').forEach(b=>b.disabled=!cur||!ok1||!ok0||busy);
}
v.addEventListener('timeupdate',()=>{ if(!v.duration)return;
  if(!watched && (v.currentTime>=v.duration-0.5 || (maxT>v.duration*0.8 && v.currentTime<maxT-1))){watched=true; refresh()}
  maxT=Math.max(maxT,v.currentTime) });
v.addEventListener('seeked',()=>{ if(v.duration && v.currentTime>=v.duration-0.5 && !watched){watched=true; refresh()} });
async function load(anon){
  busy=true; cur=null; refresh();
  const q=anon?('?anon='+anon):''; const r=await (await fetch('/api/next'+q)).json();
  const inf=r.info||{};
  $('status').textContent=`mode ${MODE} | ${JSON.stringify(inf)}`;
  if(inf.total!==undefined) $('prog').textContent=`${MODE.toUpperCase()}: ${inf.done} of ${inf.total} labeled`;
  else if(inf.done!==undefined) $('prog').textContent=`${MODE.toUpperCase()}: ${inf.done} labeled`+(inf.minutes!==undefined?` · ${inf.minutes.toFixed(1)} active min`:'');
  msg(inf.msg||inf.error||'');
  t0ans=null; watched=false; maxT=0; $('note').value='';
  $('adj').innerHTML=r.adj?('ADJUDICATE: first label = <b>'+r.adj.a+'</b>, recheck = <b>'+r.adj.b+'</b>. Apply the frozen rule; if still unsure press 5.'):'';
  if(!r.anon){v.removeAttribute('src');v.load();busy=false;
    if(MODE=='pilot'&&!inf.error){$('prog').textContent='PILOT COMPLETE ✔'; msg('All pilot clips are labeled. Tell Claude "pilot done".')}
    refresh();return}
  $('status').textContent+=' | clip '+r.anon;
  const b=await (await fetch('/clip/'+r.anon)).blob(); v.src=URL.createObjectURL(b); v.playbackRate=REVIEW?1:.5; v.play().catch(()=>{});
  cur=r.anon; busy=false; shownAt=performance.now(); refresh();
}
function t0(x){ if(!cur||!watched||busy)return; t0ans=x; document.activeElement.blur(); msg(''); refresh() }
async function lab(label,reason=''){
  document.activeElement.blur();
  if(!cur||busy)return;
  if(REVIEW&&performance.now()-shownAt<LOCK_MS)return;   // stops a double-press answering a clip not yet seen
  if(!REVIEW&&!watched){msg('Watch the clip to the end first (STEP 1).');return}
  if(NEED_T0&&t0ans===null){msg('Answer the yellow-frame question first: press Y or N (STEP 2).');return}
  busy=true; refresh();
  const name=label+(reason?(' / '+reason):''), done=cur;
  const res=await fetch('/api/label',{method:'POST',body:JSON.stringify({anon:cur,label,reason,t0_ok:t0ans,note:$('note').value,
    view_ms:Math.round(performance.now()-shownAt),video_t:Math.max(maxT,v.currentTime||0)})});
  if(!res.ok){busy=false; msg('SAVE FAILED ('+res.status+') - tell Claude'); refresh(); return}
  hist.push(done);
  $('banner').textContent='✔ Saved '+done+': '+name.toUpperCase()+'   — next clip loaded (Backspace to redo)';
  setTimeout(()=>{ if($('banner').textContent.includes(done)) $('banner').textContent='' },4000);
  load();
}
$('note').addEventListener('keydown',e=>{ if(e.key=='Enter'||e.key=='Escape'){e.preventDefault(); $('note').blur()} });
document.addEventListener('keydown',e=>{
  if(e.target.tagName=='INPUT')return;
  if(e.repeat)return;
  const k=e.key.toLowerCase();
  if(k==' '){e.preventDefault(); v.paused?v.play():v.pause()}
  else if(k==','){v.pause(); v.currentTime=Math.max(0,v.currentTime-1/30)}
  else if(k=='.'){v.pause(); v.currentTime=Math.min(v.duration||1e9,v.currentTime+1/30)}
  else if(REVIEW){ if(k=='k')lab('keep'); else if(k=='1')lab('exclude','not_attempt');
    else if(k=='backspace'&&hist.length&&!busy){e.preventDefault(); load(hist.pop())} }
  else if(k=='s')lab('success'); else if(k=='f')lab('fail');
  else if('12345'.includes(k)&&k.length==1)lab('exclude',{1:'not_attempt',2:'occluded',3:'truncated',4:'early_release',5:'ambiguous'}[k]);
  else if(k=='y'&&NEED_T0)t0(true); else if(k=='n'&&NEED_T0)t0(false);
  else if(k=='backspace'&&hist.length&&!busy){e.preventDefault(); load(hist.pop())}
});
document.querySelectorAll('button').forEach(b=>b.addEventListener('mouseup',()=>b.blur()));
load();
</script></body></html>"""


def make_handler(mode, a):
    rows = a.set_index("anon")
    session = f"{mode}-{int(time.time())}"
    log_event(dict(kind="start", mode=mode, session=session))

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x): pass

        def send(self, code, body, ctype):
            self.send_response(code); self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                return self.send(200, PAGE.replace("__MODE__", mode).encode(), "text/html; charset=utf-8")
            if self.path.startswith("/api/next"):
                if "anon=" in self.path:   # going back to a previous clip in this session
                    anon, info = self.path.split("anon=")[1], dict(msg="re-labeling a previous clip (last label counts)")
                else:
                    anon, info = next_item(mode, a)
                body = dict(anon=anon, info=info)
                if anon and mode == "adjudicate":
                    l1, l2 = effective_labels()[anon], latest("recheck")[anon]
                    body["adj"] = dict(a=f"{l1['label']} {l1.get('reason', '')}", b=f"{l2['label']} {l2.get('reason', '')}")
                return self.send(200, json.dumps(body).encode(), "application/json")
            if self.path.startswith("/clip/"):
                anon = self.path.split("/")[-1]
                if anon not in rows.index: return self.send(404, b"no", "text/plain")
                if not clip_path(anon).exists():
                    r = rows.loc[anon].to_dict(); r["anon"] = anon; render(r)
                return self.send(200, clip_path(anon).read_bytes(), "video/mp4")
            self.send(404, b"no", "text/plain")

        def do_POST(self):
            if self.path == "/api/label":
                d = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                anon = d["anon"]
                if anon not in rows.index: return self.send(400, b"bad", "text/plain")
                allowed = ("keep", "exclude") if mode == "review" else ("success", "fail", "exclude")
                if d["label"] not in allowed: return self.send(400, b"bad label", "text/plain")
                log_event(dict(kind="label", mode=mode, session=session, anon=anon, attempt_id=rows.loc[anon, "attempt_id"],
                               label=d["label"], reason=d.get("reason", ""), t0_ok=d.get("t0_ok"), note=d.get("note", ""),
                               view_ms=d.get("view_ms"), video_t=d.get("video_t")))
                # render ahead: next 3 in queue
                def ahead():
                    try:
                        nx, _ = next_item(mode, a)
                        if nx and not clip_path(nx).exists():
                            r = rows.loc[nx].to_dict(); r["anon"] = nx; render(r)
                    except Exception as ex: print("render-ahead:", ex)
                threading.Thread(target=ahead, daemon=True).start()
                return self.send(200, b"{}", "application/json")
            self.send(404, b"no", "text/plain")
    return H


# ---------------------------------------------------------------- export / freeze / status
def export():
    a = attempts(); base = a[["anon", "attempt_id", "set", "episode_index", "attempt_k", "group", "label_rank"]]
    def frame(mode):
        l = latest(mode)
        return pd.DataFrame([dict(anon=k, label=e["label"], reason=e.get("reason", ""), t0_ok=e.get("t0_ok"),
                                  note=e.get("note", ""), time=e["time"]) for k, e in l.items()])
    p = frame("pilot")
    if len(p): base.merge(p, on="anon").to_csv(ANN / "labels_pilot.csv", index=False)
    lab = frame("label")
    auto = a[a.auto_reason != ""][["anon"]].assign(label="exclude", reason=a.auto_reason[a.auto_reason != ""], source="auto_rule")
    init = pd.concat([lab.assign(source="human"), auto], ignore_index=True) if len(lab) else auto
    init = base.merge(init, on="anon")
    init.to_csv(ANN / "labels_initial.csv", index=False)
    re = frame("recheck")
    pending = set(review_ids()) - set(latest("review"))
    if pending and len(re):
        print(f"WARNING: {len(pending)} A2 review clips not done -> labels_final.csv NOT written"); return
    # A2: recheck is compared with, and final labels start from, the labels after the review
    eff = effective_labels()
    lab = pd.DataFrame([dict(anon=k, label=e["label"], reason=e.get("reason", "")) for k, e in eff.items()])
    if len(re):
        au = base.merge(lab[["anon", "label", "reason"]], on="anon").merge(re[["anon", "label", "reason"]], on="anon", suffixes=("_initial", "_recheck"))
        au["agree"] = (au.label_initial == au.label_recheck) & (au.reason_initial.fillna("") == au.reason_recheck.fillna(""))
        adj = frame("adjudicate")
        if len(adj): au = au.merge(adj[["anon", "label", "reason"]].rename(columns=dict(label="label_adjudicated", reason="reason_adjudicated")), on="anon", how="left")
        au.to_csv(ANN / "relabel_audit.csv", index=False)
        fin = init.copy()
        for i, r in fin.iterrows():
            e = eff.get(r.anon)
            if e and e.get("reviewed"):
                fin.loc[i, ["label", "reason"]] = [e["label"], e.get("reason", "")]; fin.loc[i, "source"] = "review_A2"
        if len(adj):
            m = adj.set_index("anon")
            for i, r in fin.iterrows():
                if r.anon in m.index:
                    fin.loc[i, ["label", "reason"]] = m.loc[r.anon, ["label", "reason"]].values; fin.loc[i, "source"] = "adjudicated"
        missing = set(disagreements()) - set(adj.anon if len(adj) else [])
        if missing: print(f"WARNING: {len(missing)} disagreements not adjudicated -> labels_final.csv NOT written"); return
        fin.to_csv(ANN / "labels_final.csv", index=False)
        print("labels_final.csv:", fin.label.value_counts().to_dict(), "| recheck agreement:", f"{au.agree.mean():.3f} (n={len(au)})")
    print("labels_initial.csv:", init.groupby(["source", "label"]).size().to_dict())


def freeze():
    d = json.loads(PROTO.read_text())
    if d.get("status", "").startswith("frozen"): sys.exit("already frozen")
    d["status"] = "frozen " + time.strftime("%Y-%m-%d %H:%M:%S %Z")
    d["labeling"] = dict(budget_minutes=BUDGET_MIN, reasons=list(REASONS.values()) + ["video_mismatch"],
                         auto_rules={"window_truncated": "exclude/truncated", "video_mismatch": "exclude/video_mismatch"},
                         label_views=["camera2 (front, 640x480)", "camera1 (overhead)", "camera3 (wrist)"],
                         clarifications=["miss then re-open/retry inside the outcome window -> this close is fail", "truncated only when the video ends before t_close+4s"],
                         recheck="10% (min 15) of human labels, seed 467, order seed 4670, earlier label hidden",
                         tool_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    PROTO.write_text(json.dumps(d, indent=2))
    h = hashlib.sha256(PROTO.read_bytes()).hexdigest()
    (ROOT / "splits/protocol.sha256").write_text(h + "  protocol.json\n")
    print("frozen; sha256", h)


def status():
    a = attempts(); h = human_queue(a)
    print(f"attempts {len(a)} | human-labelable {len(h)} | auto-excluded {len(a) - len(h)} {a.auto_reason.value_counts().drop('', errors='ignore').to_dict()}")
    print("clips rendered:", len(list(CLIPS.glob('c*.mp4'))) if CLIPS.exists() else 0)
    for m in ("pilot", "label", "review", "recheck", "adjudicate"):
        l = latest(m)
        if l: print(m, len(l), pd.Series([e["label"] for e in l.values()]).value_counts().to_dict(), f"{active_minutes(m):.1f} active min" if m == "label" else "")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["prerender", "serve", "freeze", "export", "status", "reset"])
    ap.add_argument("--mode", choices=["pilot", "label", "review", "recheck", "adjudicate"])
    ap.add_argument("--n", type=int, default=60); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--port", type=int, default=8765)
    x = ap.parse_args()
    ANN.mkdir(exist_ok=True); CLIPS.mkdir(exist_ok=True)
    if x.cmd == "prerender": prerender(x.n, x.procs)
    elif x.cmd == "serve":
        if not x.mode: sys.exit("--mode required")
        srv = ThreadingHTTPServer(("127.0.0.1", x.port), make_handler(x.mode, attempts()))
        print(f"GRIP labeling ({x.mode}) on http://localhost:{x.port}  (Ctrl-C to stop; every label is saved immediately)", flush=True)
        srv.serve_forever()
    elif x.cmd == "reset":   # void earlier labels of this mode (kept in the log for audit)
        if x.mode != "pilot": sys.exit("reset is only allowed for --mode pilot")
        log_event(dict(kind="reset", mode=x.mode, reason="UI gave no save feedback; rapid clicks labeled unwatched clips")); print("pilot reset")
    elif x.cmd == "freeze": freeze()
    elif x.cmd == "export": export()
    else: status()
