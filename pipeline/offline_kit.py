"""Offline labeling kit for annotator B (no server, no internet needed).

  build  [--n-pool 250]   choose B's clips (200 OVERLAP + n pool clips nobody has labeled), write
                          annotations/v2_offline_B.csv (reserves them: the live server no longer gives them to A),
                          and build exports/GRIP_labeling_kit_B.zip (START_HERE.html + clips/ + README.txt)
  import FILE.json        merge B's saved labels file into annotations/label_v2_log.jsonl (who=B, source=offline);
                          safe to run again with a newer file (only new/changed labels are appended)
  release                 give B's unlabeled reserved pool clips back to the live pool (e.g. if she stops early)

Same clips, same rules, same keys as the live tool; clip ids are the v2 anon ids.
"""
import argparse, json, shutil, sys, time, zipfile
from pathlib import Path
import numpy as np, pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import label_v2 as L

RES = L.ANN / "v2_offline_B.csv"
KIT = L.ROOT / "exports" / "GRIP_labeling_kit_B"


def build(n_pool):
    if RES.exists(): sys.exit(f"{RES} exists already (kit was built). Use `release` first if you really want a new kit.")
    a = L.attempts(); Q = L.queues(a); done = L.latest("label")
    free = [x for x in Q["pool"] if x not in done]
    pool_b = free[-n_pool:]                          # A's live stream takes the pool from the front
    clips = list(Q["overlap"]) + pool_b
    order = list(np.random.default_rng(L.SEED + 3).permutation(clips))
    rows = a.set_index("anon")
    pd.DataFrame(dict(anon=order, attempt_id=[rows.loc[x, "attempt_id"] for x in order],
                      queue=["overlap" if x in set(Q["overlap"]) else "pool" for x in order])).to_csv(RES, index=False)
    if KIT.exists(): shutil.rmtree(KIT)
    (KIT / "clips").mkdir(parents=True)
    for x in order: shutil.copyfile(L.CLIPS / f"{rows.loc[x, 'mid_anon']}.mp4", KIT / "clips" / f"{x}.mp4")
    (KIT / "START_HERE.html").write_text(PAGE.replace("__CLIPS__", json.dumps(order)).replace("__KIT__", time.strftime("%Y%m%d")))
    (KIT / "README.txt").write_text(README)
    z = KIT.with_suffix(".zip"); z.unlink(missing_ok=True)
    with zipfile.ZipFile(z, "w", zipfile.ZIP_STORED) as f:            # mp4 is already compressed
        for p in sorted(KIT.rglob("*")):
            if p.is_file(): f.write(p, Path(KIT.name) / p.relative_to(KIT))
    print(f"kit: {len(order)} clips ({len(Q['overlap'])} overlap + {len(pool_b)} pool) -> {z} ({z.stat().st_size / 1e6:.0f} MB)")


def import_file(fn):
    d = json.loads(Path(fn).read_text())
    if d.get("annotator") != "B": sys.exit("not a GRIP annotator-B labels file")
    res = set(pd.read_csv(RES).anon); rows = L.attempts().set_index("anon")
    have = {(e["anon"], e.get("client_ts")) for e in L.events() if e.get("who") == "B" and e.get("source") == "offline"}
    n = 0
    for e in sorted(d["labels"].values(), key=lambda e: e["client_ts"]):
        if e["anon"] not in res or (e["anon"], e["client_ts"]) in have: continue
        ok = (e["label"] == "success") or (e["label"] == "fail" and e.get("fail_type") in L.FAIL_TYPES.values()) or \
             (e["label"] == "exclude" and e.get("reason") in L.EXCL.values())
        if not ok: print("skipping malformed", e); continue
        L.log_event(dict(kind="label", mode="label", who="B", source="offline", session=f"offline-{d.get('kit')}",
                         anon=e["anon"], attempt_id=rows.loc[e["anon"], "attempt_id"], label=e["label"],
                         reason=e.get("reason", ""), fail_type=e.get("fail_type", ""), note=e.get("note", ""),
                         view_ms=e.get("view_ms"), client_ts=e["client_ts"], client_time=e.get("time")))
        n += 1
    print(f"imported {n} new labels from {fn} ({len(d['labels'])} in file, {len(res)} in kit)")


def release():
    if not RES.exists(): sys.exit("no kit reserved")
    r = pd.read_csv(RES); b = L.latest("label", "B")
    keep = r[(r.queue == "overlap") | r.anon.isin(b)]
    print(f"released {len(r) - len(keep)} unlabeled pool clips back to the live pool")
    keep.to_csv(RES, index=False)


README = """GRIP grasp labeling - offline kit
=================================
1. Unzip this folder anywhere (keep START_HERE.html next to the clips folder).
2. Double-click START_HERE.html. Chrome or Edge recommended; Firefox works too. No internet needed.
3. Read the rules on the right side of the page, then label. Every label is saved in the browser immediately,
   so you can close it and come back later - use the SAME browser and the SAME folder location.
4. At the end of every session click "Save labels file" (top right). It downloads grip_labels_B_....json.
   Send the newest file to Shreyash. (It always contains ALL your labels so far.)
If you ever change computer/browser: click "Load labels file" and pick your newest saved file to continue.
"""

PAGE = r"""<!doctype html><html><head><meta charset=utf-8><title>GRIP labeling (offline)</title><style>
body{background:#111;color:#ddd;font:15px system-ui,sans-serif;margin:0;padding:12px}
#wrap{display:flex;gap:16px;flex-wrap:wrap} video{width:960px;max-width:100%;background:#000}
.k{display:inline-block;border:1px solid #666;border-radius:4px;padding:1px 6px;margin:0 2px;background:#222;font-family:monospace}
#rules{max-width:430px;line-height:1.35} h3{margin:6px 0}
button{background:#333;color:#eee;border:1px solid #666;border-radius:4px;padding:6px 10px;margin:2px;cursor:pointer;font-size:14px}
button:disabled{opacity:.35;cursor:not-allowed} .grp{margin-top:8px}
.step{margin-top:10px;padding:8px;border:2px solid #fc6;border-radius:6px} #top{display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap}
.save{background:#264;border-color:#6c6;font-weight:bold}
</style></head><body>
<div id=top><div id=prog style="font-size:20px;font-weight:bold;color:#9cf"></div>
<div><button class=save onclick="saveFile()">Save labels file</button> <button onclick="$('ld').click()">Load labels file</button>
<input type=file id=ld accept=".json" style="display:none"></div></div>
<div id=banner style="font-size:18px;font-weight:bold;min-height:1.4em;color:#6f6"></div>
<div id=msg style="color:#fc6;font-weight:bold;min-height:1.2em"></div>
<div id=wrap><div>
<video id=v controls loop muted playsinline></video>
<div>speed: <button onclick="sp(.25)">0.25x</button><button onclick="sp(.5)">0.5x</button><button onclick="sp(1)">1x</button>
 &nbsp; <span class=k>space</span> play/pause <span class=k>,</span>/<span class=k>.</span> frame step <span class=k>Backspace</span> previous clip</div>
<div class=step>Label the <b style="color:#f55">RED-border</b> close:
<div class=grp><button class=lb onclick="lab('success')"><b>S</b> success</button></div>
<div class=grp>fail: <button class=lb onclick="lab('fail','','missed')"><b>M</b> missed</button><button class=lb onclick="lab('fail','','pushed')"><b>P</b> pushed / knocked</button>
<button class=lb onclick="lab('fail','','dropped')"><b>D</b> dropped / slipped</button><button class=lb onclick="lab('fail','','other')"><b>F</b> other fail</button></div>
<div class=grp>exclude: <button class=lb onclick="lab('exclude','not_attempt')">1 not_attempt</button><button class=lb onclick="lab('exclude','occluded')">2 occluded</button>
<button class=lb onclick="lab('exclude','truncated')">3 truncated</button><button class=lb onclick="lab('exclude','early_release')">4 early_release</button>
<button class=lb onclick="lab('exclude','ambiguous')">5 ambiguous</button></div></div>
<div style="margin-top:8px">note (optional; Enter when done): <input id=note size=50 style="background:#222;color:#eee;border:1px solid #555"></div>
<div id=status style="color:#777;font-size:12px;margin-top:8px"></div>
</div>
<div id=rules><h3>Rules</h3>
<b>Video:</b> big = front camera; top-right = overhead camera; bottom-right = wrist camera.
Yellow border = t0. Red border = t_close (the moment the robot is told to close the gripper). Red bar = 4 s outcome window.<br><br>
<b>S success</b>: the cube visibly <u>clears the table</u> between the fingers and stays held <u>continuously &ge; 1.0 s</u> inside the red window.<br><br>
<b>Fail</b> = a real attempt at the cube that does not meet that, with enough of the window visible. Pick the type:<br>
<span class=k>M</span> <b>missed</b>: the fingers close without getting the cube between them.<br>
<span class=k>P</span> <b>pushed</b>: the gripper knocks / pushes / tips the cube instead of grasping it.<br>
<span class=k>D</span> <b>dropped</b>: the cube was between the fingers but slipped, fell, or never cleared the table / was held &lt; 1 s.<br>
<span class=k>F</span> <b>other</b>: any other fail (add a note if you can).<br>
<b>Miss then retry</b> inside the window: <u>this</u> close is a fail.<br><br>
<b>Exclude</b>: <span class=k>1</span> not_attempt (close at rest / after the drop / not aimed at the cube) &middot; <span class=k>2</span> occluded &middot;
<span class=k>3</span> truncated (only if the video itself ends before the red bar is full) &middot; <span class=k>4</span> early_release (lifted, then deliberately released over the bowl before 1 s) &middot;
<span class=k>5</span> ambiguous.<br><br>Judge only the red-border close. Unsure between success and fail &rarr; <span class=k>5</span>.</div></div>
<script>
const CLIPS=__CLIPS__, KIT="__KIT__", SK="grip_v2_B_labels_"+KIT; const $=id=>document.getElementById(id), v=$('v');
let L={}, cur=null, hist=[], shownAt=0, sinceSave=0, storeOK=true;
try{ L=JSON.parse(localStorage.getItem(SK)||'{}') }catch(e){ storeOK=false }
function persist(){ try{ localStorage.setItem(SK,JSON.stringify(L)) }catch(e){ storeOK=false; msg('Browser storage is blocked - click "Save labels file" often!') } }
function sp(r){v.playbackRate=r; document.activeElement.blur()}
function msg(t){$('msg').textContent=t||''}
function next(){ return CLIPS.find(x=>!L[x]) }
function show(anon){
  const n=Object.keys(L).length; $('prog').textContent=`${n} of ${CLIPS.length} labeled`;
  if(!anon){ cur=null; v.removeAttribute('src'); v.load(); msg('All clips labeled - thank you! Click "Save labels file" and send it to Shreyash.'); upd(); return }
  cur=anon; $('note').value=L[anon]?.note||''; $('status').textContent='clip '+anon+(L[anon]?'  (already labeled: '+L[anon].label+' - a new key press replaces it)':'');
  v.src='clips/'+anon+'.mp4'; v.playbackRate=.5; v.play().catch(()=>{}); shownAt=performance.now(); upd();
}
function upd(){ document.querySelectorAll('.lb').forEach(b=>b.disabled=!cur) }
v.addEventListener('error',()=>msg('Video '+cur+' could not load. Keep START_HERE.html next to the "clips" folder (unzip the whole folder first).'));
function lab(label,reason='',ft=''){
  document.activeElement.blur(); if(!cur||performance.now()-shownAt<400)return;
  L[cur]={anon:cur,label,reason,fail_type:ft,note:$('note').value,view_ms:Math.round(performance.now()-shownAt),client_ts:Date.now(),time:new Date().toISOString()};
  persist(); hist.push(cur); sinceSave++;
  $('banner').textContent='✔ Saved '+cur+': '+(label+(reason?' / '+reason:'')+(ft?' / '+ft:'')).toUpperCase()+'  (Backspace to redo)';
  if(sinceSave>=50) msg('Reminder: click "Save labels file" now and then, as a backup.'); else msg(storeOK?'':'Browser storage is blocked - click "Save labels file" often!');
  show(next());
}
function saveFile(){
  const blob=new Blob([JSON.stringify({annotator:"B",kit:KIT,saved:new Date().toISOString(),n:Object.keys(L).length,labels:L},null,1)],{type:'application/json'});
  const a=document.createElement('a'); a.href=URL.createObjectURL(blob);
  a.download='grip_labels_B_'+new Date().toISOString().slice(0,16).replace(/[:T]/g,'-')+'_n'+Object.keys(L).length+'.json'; a.click();
  sinceSave=0; msg('Labels file downloaded ('+Object.keys(L).length+' labels). Send the newest one to Shreyash.');
}
$('ld').addEventListener('change',async e=>{ const f=e.target.files[0]; if(!f)return;
  try{ const d=JSON.parse(await f.text()); if(d.annotator!=='B'||!d.labels) throw 0;
    let n=0; for(const [k,x] of Object.entries(d.labels)) if(CLIPS.includes(k)&&(!L[k]||L[k].client_ts<x.client_ts)){L[k]=x;n++}
    persist(); msg('Loaded '+n+' labels from '+f.name); show(next()) }catch(_){ msg('That is not a GRIP labels file.') } });
$('note').addEventListener('keydown',e=>{ if(e.key=='Enter'||e.key=='Escape'){e.preventDefault(); $('note').blur()} });
document.addEventListener('keydown',e=>{
  if(e.target.tagName=='INPUT'||e.repeat)return; const k=e.key.toLowerCase();
  if(k==' '){e.preventDefault(); v.paused?v.play():v.pause()}
  else if(k==','){v.pause(); v.currentTime=Math.max(0,v.currentTime-1/30)}
  else if(k=='.'){v.pause(); v.currentTime=Math.min(v.duration||1e9,v.currentTime+1/30)}
  else if(k=='s')lab('success');
  else if('mpdf'.includes(k)&&k.length==1)lab('fail','',{m:'missed',p:'pushed',d:'dropped',f:'other'}[k]);
  else if('12345'.includes(k)&&k.length==1)lab('exclude',{1:'not_attempt',2:'occluded',3:'truncated',4:'early_release',5:'ambiguous'}[k]);
  else if(k=='backspace'&&hist.length){e.preventDefault(); show(hist.pop())}
});
window.addEventListener('beforeunload',e=>{ if(sinceSave>0){e.preventDefault(); e.returnValue=''} });
document.querySelectorAll('button').forEach(b=>b.addEventListener('mouseup',()=>b.blur()));
show(next());
</script></body></html>"""


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "import", "release"]); ap.add_argument("file", nargs="?")
    ap.add_argument("--n-pool", type=int, default=250)
    x = ap.parse_args()
    if x.cmd == "build": build(x.n_pool)
    elif x.cmd == "import": import_file(x.file)
    else: release()
