"""Laptop -> server: copy finished grasp trials to the lab server while the robot keeps working.

Uses only the Python standard library and the OpenSSH `ssh`/`scp` that ship with Windows 10/11.
Run it in a SECOND terminal next to grasp_executor.py:

  python hardware/sync_runs.py --host <user>@<server>           # watch: copy each trial as soon as it is finished
  python hardware/sync_runs.py --host <user>@<server> --once    # copy everything not yet copied, then exit

(or set the environment variable GRIP_SERVER=<user>@<server> and drop --host).
Needs key-based SSH login to the server (`ssh <user>@<server>` must work without a password prompt).

What is copied, per session runs/grasp_<time>/:
  trials/NNNN/    each finished trial (mp4 + depth npz + frames.json), once, after its line is in trials.jsonl
  trials.jsonl, session.json   re-copied whenever they change (small)
It never deletes anything, on either side. What was sent is remembered in runs/.synced.json, so it is safe
to stop and restart. Remote location: ~/grip/hardware/runs/<session>/ on the server.

Live feed (on by default, --no-live to switch off): the newest session's live.json + live_<cam>.jpg (written by
grasp_executor.py, grip_live/live.py) are streamed every second over ONE persistent SSH connection to
hardware/live_recv.py on the server. No port is opened on either machine. On the server:
  python3 hardware/watch_runs.py --live       # status line every 2 s
  cat ~/grip/hardware/runs/LIVE.json           # newest status;  runs/<session>/live_d415.jpg = newest image
"""
import argparse, base64, json, os, subprocess, sys, threading, time
sys.stdout.reconfigure(line_buffering=True)
from pathlib import Path

HW = Path(__file__).resolve().parent
RUNS = HW / "runs"
STATE = RUNS / ".synced.json"
REMOTE = "grip/hardware/runs"          # relative to the remote home directory


def load_state():
    try: return json.loads(STATE.read_text())
    except Exception: return {}


def save_state(s):
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(s, indent=1)); os.replace(tmp, STATE)


def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0: raise RuntimeError(f"{' '.join(cmd[:2])} failed: {r.stderr.strip()[:300]}")


def done_trials(sess):
    """Trial indices whose record is complete in trials.jsonl (the trial folder is closed by then)."""
    f = sess / "trials.jsonl"
    if not f.exists(): return []
    out = []
    for line in f.read_text().splitlines():
        try: out.append(int(json.loads(line)["idx"]))
        except Exception: pass                      # a half-written last line: picked up next round
    return out


def sync_once(host, state, ssh_opts):
    n_new = 0
    for sess in sorted(RUNS.glob("grasp_*")):
        if not sess.is_dir(): continue
        st = state.setdefault(sess.name, dict(trials=[], small={}))
        rdir = f"{REMOTE}/{sess.name}"
        todo = [i for i in done_trials(sess) if i not in st["trials"] and (sess / "trials" / f"{i:04d}").is_dir()]
        small = {p.name: p.stat().st_mtime for p in (sess / "trials.jsonl", sess / "session.json") if p.exists()}
        changed = [k for k, t in small.items() if st["small"].get(k) != t]
        if not todo and not changed: continue
        if not st.get("mkdir"):
            run(["ssh", *ssh_opts, host, f"mkdir -p {rdir}/trials"]); st["mkdir"] = True
        for i in todo:
            t0 = time.time()
            run(["scp", *ssh_opts, "-q", "-r", str(sess / "trials" / f"{i:04d}"), f"{host}:{rdir}/trials/"])
            st["trials"].append(i); save_state(state); n_new += 1
            print(f"{sess.name} trial {i:04d} sent ({time.time() - t0:.1f} s)")
        for k in changed:
            run(["scp", *ssh_opts, "-q", str(sess / k), f"{host}:{rdir}/"]); st["small"][k] = small[k]
        save_state(state)
    return n_new


class LiveSender(threading.Thread):
    """Streams the newest session's live.json / live_*.jpg to live_recv.py on the server; reconnects on failure."""

    def __init__(self, host, ssh_opts, every=1.0):
        super().__init__(daemon=True); self.host, self.opts, self.every = host, ssh_opts, every
        self.proc, self.sent, self.stop = None, {}, threading.Event()

    def connect(self):
        self.proc = subprocess.Popen(["ssh", *self.opts, "-o", "ServerAliveInterval=15", self.host,
                                      "python3 -u grip/hardware/live_recv.py"],
                                     stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.sent = {}

    def newest(self):
        c = [p for p in RUNS.glob("grasp_*/live.json")]
        return max(c, key=lambda p: p.stat().st_mtime).parent if c else None

    def run(self):
        warned = False
        while not self.stop.wait(self.every):
            try:
                sess = self.newest()
                if sess is None: continue
                msg = dict(session=sess.name, jpg={})
                for f in [sess / "live.json", *sess.glob("live_*.jpg")]:
                    try: t = f.stat().st_mtime
                    except OSError: continue
                    if self.sent.get(str(f)) == t: continue
                    data = f.read_bytes()
                    if f.suffix == ".json": msg["live"] = json.loads(data)
                    else: msg["jpg"][f.stem[5:]] = base64.b64encode(data).decode()
                    self.sent[str(f)] = t
                if "live" not in msg and not msg["jpg"]: continue
                if self.proc is None or self.proc.poll() is not None: self.connect()
                self.proc.stdin.write((json.dumps(msg) + "\n").encode()); self.proc.stdin.flush(); warned = False
            except (OSError, ValueError) as e:              # broken pipe / half-written file: reconnect next round
                if not warned: print("live feed interrupted (will reconnect):", e); warned = True
                try: self.proc.kill()
                except Exception: pass
                self.proc = None; self.stop.wait(5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("GRIP_SERVER"), help="<user>@<server> (or env GRIP_SERVER)")
    ap.add_argument("--once", action="store_true"); ap.add_argument("--every", type=float, default=10, help="seconds")
    ap.add_argument("--port", type=int, default=None, help="SSH port if not 22")
    ap.add_argument("--no-live", action="store_true", help="do not stream live.json / live_*.jpg")
    a = ap.parse_args()
    if not a.host: sys.exit("give --host <user>@<server> or set GRIP_SERVER")
    ssh_opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"] + (["-o", f"Port={a.port}"] if a.port else [])
    RUNS.mkdir(exist_ok=True); state = load_state()
    try:
        run(["ssh", *ssh_opts, a.host, "true"])
    except RuntimeError as e:
        sys.exit(f"cannot reach the server without a password ({e}). Set up an SSH key first (see hardware/WORKFLOW.md).")
    print(f"syncing {RUNS} -> {a.host}:~/{REMOTE}  ({'once' if a.once else f'every {a.every:.0f} s, Ctrl-C to stop'})")
    live = None
    if not a.once and not a.no_live:
        live = LiveSender(a.host, ssh_opts); live.start(); print("live feed on (newest session -> server runs/LIVE.json)")
    try:
        while True:
            try:
                sync_once(a.host, state, ssh_opts)
            except RuntimeError as e:                # network hiccup: never crash, retry next round
                print("sync error (will retry):", e)
            if a.once: break
            time.sleep(a.every)
    except KeyboardInterrupt:
        pass
    if live is not None:
        live.stop.set()
        if live.proc is not None:
            try: live.proc.stdin.close(); live.proc.wait(timeout=5)
            except Exception: live.proc.kill()
    print("sync stopped; anything not sent yet goes next time")


if __name__ == "__main__":
    main()
