"""Server side of the live feed. Started by sync_runs.py on the laptop over its SSH connection; not run by hand.

Reads one JSON message per line on stdin: {"session": name, "live": {...live.json...}, "jpg": {cam: base64}}
and writes, under ~/grip/hardware/runs/:
  LIVE.json                       the newest status + "received" time (what `watch_runs.py --live` shows)
  <session>/live.json, live_<cam>.jpg
  <session>/live_events.log       one line whenever state / phase / trial / message changes
Standard library only (runs with the system python3). Files are written atomically and readable only by you.
"""
import base64, json, os, sys, time
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
os.umask(0o077)


def atomic(path, data):
    tmp = path.with_name(path.name + ".tmp"); tmp.write_bytes(data); os.replace(tmp, path)


last = {}
for line in sys.stdin:
    try:
        m = json.loads(line); sess = Path(m["session"]).name           # no path tricks: a bare folder name only
        if not sess.startswith("grasp_"): continue
        d = RUNS / sess; d.mkdir(parents=True, exist_ok=True)
        L = m.get("live")
        if L is not None:
            L["received"] = time.strftime("%Y-%m-%d %H:%M:%S"); L["received_t"] = time.time()
            b = json.dumps(L, indent=1).encode(); atomic(d / "live.json", b); atomic(RUNS / "LIVE.json", b)
            key = tuple(L.get(k) for k in ("state", "phase", "trial", "message")); old = last.get(sess, (None, -1))
            if old[0] != key or old[1] != L.get("trials_done"):
                with open(d / "live_events.log", "a") as f:
                    if old[1] != L.get("trials_done") and L.get("last_trial"): f.write(f"{L.get('t_str')}  DONE     {L['last_trial']}\n")
                    if old[0] != key: f.write(f"{L.get('t_str')}  {str(L.get('state')):<8} trial {L.get('trial')}  phase {L.get('phase')}"
                                              + (f"  | {L['message']}" if L.get("message") else "") + "\n")
                last[sess] = (key, L.get("trials_done"))
        for cam, b64 in (m.get("jpg") or {}).items():
            atomic(d / f"live_{Path(cam).name}.jpg", base64.b64decode(b64))
    except Exception as e:
        print("live_recv: bad message:", e, file=sys.stderr)
