"""Server side of the laptop -> server link. Started by sync_runs.py over SSH (two persistent connections:
'live' for status/images, 'bulk' for trial recordings); not run by hand.

Protocol on stdin: one JSON line per message; a "file" message is followed by exactly `size` raw bytes.
  {"kind":"status","live":{...},"link":{...}}   -> runs/LIVE.json, runs/<session>/live.json, live_events.log
  {"kind":"image","session":s,"cam":c,"jpg":b64} -> runs/<session>/live_<cam>.jpg
  {"kind":"trial_done"|..., "session":s, ...}    -> live_events.log
  {"kind":"ping","id":n}                         -> stdout "pong <n> <server time>"
  {"kind":"file","path":rel,"size":n,"id":k}     -> runs/<rel> (tmp + rename) -> stdout "ack <k> <n>"
  "root": "laptop_sim" on a message puts it under runs/laptop_sim/ (sim sessions run on the laptop).
Paths are checked against the session layout, so nothing can be written outside runs/<session>/.
Standard library only (system python3). Files are readable only by you.
"""
import base64, json, os, re, sys, time
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
OK_PATH = re.compile(r"^(laptop_sim/)?grasp_\d{8}_\d{6}/(trials\.jsonl|session\.json|trials/\d{4}/[A-Za-z0-9_.]+)$|^linktest/blob\.bin$")
ROOTS = ("", "laptop_sim")                       # laptop_sim/ = sim sessions run on the laptop (sync_runs.py --sim)
OK_SESS = re.compile(r"^grasp_\d{8}_\d{6}$")
os.umask(0o077)
inp, out = sys.stdin.buffer, sys.stdout


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part"); tmp.write_bytes(data); os.replace(tmp, path)


def reply(s):
    out.write(s + "\n"); out.flush()


def log_event(d, text):
    with open(d / "live_events.log", "a") as f: f.write(text + "\n")


last = {}
while True:
    line = inp.readline()
    if not line: break
    try:
        m = json.loads(line); k = m.get("kind")
        if k == "file":
            n = int(m["size"]); data = inp.read(n)
            if len(data) != n: break                                   # connection cut mid-file: sender resends
            rel = m["path"]
            if not OK_PATH.match(rel): reply(f"err {m.get('id')} bad path"); continue
            atomic(RUNS / rel, data); reply(f"ack {m.get('id')} {n}"); continue
        if k == "ping": reply(f"pong {m.get('id')} {time.time():.6f}"); continue
        sess = (m.get("live") or {}).get("session") or m.get("session", "")
        root = m.get("root", "")
        if not OK_SESS.match(sess) or root not in ROOTS: continue
        d = RUNS / root / sess; d.mkdir(parents=True, exist_ok=True); now = time.time()
        if k == "status":
            L = m["live"]; link = m.get("link") or {}
            L["received"] = time.strftime("%Y-%m-%d %H:%M:%S"); L["received_t"] = now
            L["link_rtt_ms"] = link.get("rtt_ms"); L["root"] = root
            if link.get("clock_offset_s") is not None:              # laptop event -> written here, clock-corrected
                L["lag_ms"] = round(1000 * (now - (L["t"] + link["clock_offset_s"])), 1)
            b = json.dumps(L, indent=1).encode(); atomic(d / "live.json", b); atomic(RUNS / "LIVE.json", b)
            key = tuple(L.get(x) for x in ("state", "phase", "trial", "message"))
            old = last.get(sess, (None, -1))
            if old[1] != L.get("trials_done") and L.get("last_trial"): log_event(d, f"{L.get('t_str')}  DONE     {L['last_trial']}")
            if old[0] != key:
                log_event(d, f"{L.get('t_str')}  {str(L.get('state')):<8} trial {L.get('trial')}  phase {L.get('phase')}"
                          + (f"  | {L['message']}" if L.get("message") else "") + (f"  (lag {L['lag_ms']:.0f} ms)" if "lag_ms" in L else ""))
            last[sess] = (key, L.get("trials_done"))
        elif k == "image":
            atomic(d / f"live_{Path(m['cam']).name}.jpg", base64.b64decode(m["jpg"]))
        else:
            log_event(d, f"{time.strftime('%H:%M:%S')}  EVENT    {k} {json.dumps({x: v for x, v in m.items() if x not in ('kind', 'session')})}")
    except Exception as e:
        print("live_recv: bad message:", repr(e)[:200], file=sys.stderr)
