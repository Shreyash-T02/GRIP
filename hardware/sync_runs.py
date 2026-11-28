"""Laptop -> server: live status and finished trials, pushed the moment they exist.

Uses only the Python standard library and the OpenSSH `ssh` that ships with Windows 10/11.
Run it in a SECOND terminal next to grasp_executor.py:

  python hardware/sync_runs.py --host <user>@<server>           # live feed + send each trial as soon as it ends
  python hardware/sync_runs.py --host <user>@<server> --once    # send everything not yet sent, then exit
  python hardware/sync_runs.py --selftest                       # link test: round trip + transfer speed, no robot
  python hardware/sync_runs.py --sim                            # for `grasp_executor.py --sim` on the laptop:
                                                                #   runs/sim/ -> server runs/laptop_sim/ (kept apart)

(or set the environment variable GRIP_SERVER=<user>@<server> and drop --host).
Needs key-based SSH login to the server (`ssh <user>@<server>` must work without a password prompt).

How (no polling, no per-file logins):
  - two SSH connections are opened once and kept open, both to hardware/live_recv.py on the server:
      live  status + camera images, forwarded the moment grasp_executor.py sends them (UDP on 127.0.0.1:47615)
      bulk  trial recordings; a separate connection so a 5 MB trial never delays a status message
  - when the executor reports 'trial_done', that trial is sent at once; a scan every --every seconds
    (default 10) catches anything missed (e.g. sync_runs started late).
  - every file is acknowledged by the server before it counts as sent (runs/.synced.json); a cut connection
    reconnects by itself and resends.
  - a ping every 2 s measures the round trip; the server shows it and the clock-corrected lag in LIVE.json.
It never deletes anything, on either side. Remote location: ~/grip/hardware/runs/<session>/ on the server.
On the server:  python3 hardware/watch_runs.py --live    (and --follow for the per-trial checks)
"""
import argparse, json, os, queue, socket, subprocess, sys, threading, time
from pathlib import Path
sys.stdout.reconfigure(line_buffering=True)

HW = Path(__file__).resolve().parent
RUNS = HW / "runs"
STATE = RUNS / ".synced.json"
PREFIX = ""                                         # remote sub-folder: "" (real) or "laptop_sim/" (--sim)
RECV = "python3 -u grip/hardware/live_recv.py"     # relative to the remote home directory
LIVE_PORT = 47615


def load_state():
    try: return json.loads(STATE.read_text())
    except Exception: return {}


def save_state(s):
    tmp = STATE.with_suffix(".tmp"); tmp.write_text(json.dumps(s, indent=1)); os.replace(tmp, STATE)


class Channel:
    """One persistent `ssh host live_recv.py`. send() writes a message; replies (ack / pong) arrive on a queue."""

    def __init__(self, name, host, opts):
        self.name, self.host, self.opts = name, host, opts
        self.proc, self.replies, self.lock = None, queue.Queue(), threading.Lock()

    def _open(self):
        self.proc = subprocess.Popen(["ssh", *self.opts, "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=3",
                                      self.host, RECV], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.replies = queue.Queue(); p, q = self.proc, self.replies

        def reader():
            for line in p.stdout: q.put(line.decode(errors="replace").split())
            q.put(None)                                         # connection closed
        threading.Thread(target=reader, daemon=True).start()

    def send(self, header, payload=b""):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None: self._open()
            try:
                self.proc.stdin.write((json.dumps(header) + "\n").encode() + payload); self.proc.stdin.flush()
            except OSError:
                self.close(); raise

    def wait(self, word, ident, timeout):
        """Next reply `word ident ...` (skipping others); None on timeout or a closed connection."""
        t_end = time.time() + timeout
        while time.time() < t_end:
            try: r = self.replies.get(timeout=max(0.01, t_end - time.time()))
            except queue.Empty: return None
            if r is None: return None
            if len(r) >= 2 and r[0] in (word, "err") and r[1] == str(ident): return r if r[0] == word else None
        return None

    def close(self):
        if self.proc is not None:
            try: self.proc.stdin.close(); self.proc.wait(timeout=3)
            except Exception: self.proc.kill()
        self.proc = None


# ------------------------------------------------------------------ bulk: finished trials
def done_trials(sess):
    """Trial indices whose record is complete in trials.jsonl (the trial folder is closed by then)."""
    f = sess / "trials.jsonl"
    if not f.exists(): return []
    out = []
    for line in f.read_text().splitlines():
        try: out.append(int(json.loads(line)["idx"]))
        except Exception: pass                      # a half-written last line: picked up next round
    return out


class Bulk:
    def __init__(self, host, opts):
        self.ch = Channel("bulk", host, opts); self.n = 0

    def send_file(self, path, rel):
        data = path.read_bytes(); self.n += 1
        self.ch.send(dict(kind="file", path=rel, size=len(data), id=self.n), data)
        r = self.ch.wait("ack", self.n, timeout=30 + len(data) / 200e3)   # >= 200 kB/s or it is a stall
        if r is None or int(r[2]) != len(data): self.ch.close(); raise OSError(f"no ack for {rel}")

    def sync_once(self, state):
        n_new = 0
        for sess in sorted(RUNS.glob("grasp_*")):
            if not sess.is_dir(): continue
            st = state.setdefault(sess.name, dict(trials=[], small={}))
            todo = [i for i in done_trials(sess) if i not in st["trials"] and (sess / "trials" / f"{i:04d}").is_dir()]
            small = {p.name: p.stat().st_mtime for p in (sess / "trials.jsonl", sess / "session.json") if p.exists()}
            changed = [k for k, t in small.items() if st["small"].get(k) != t]
            for i in todo:
                t0 = time.time(); d = sess / "trials" / f"{i:04d}"; size = 0
                for f in sorted(d.iterdir()):
                    if f.is_file(): self.send_file(f, f"{PREFIX}{sess.name}/trials/{i:04d}/{f.name}"); size += f.stat().st_size
                st["trials"].append(i); save_state(state); n_new += 1
                dt = time.time() - t0
                print(f"{sess.name} trial {i:04d} sent: {size / 1e6:.1f} MB in {dt:.1f} s ({size / 1e6 / max(dt, 1e-3):.1f} MB/s)")
            for k in changed:
                self.send_file(sess / k, f"{PREFIX}{sess.name}/{k}"); st["small"][k] = small[k]
            if changed: save_state(state)
        return n_new


# ------------------------------------------------------------------ live: status + images
class Live:
    def __init__(self, host, opts, kick):
        self.ch, self.kick = Channel("live", host, opts), kick
        self.rtt, self.offset, self.n_fwd, self.warned = None, None, 0, False
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 << 20)
        self.sock.bind(("127.0.0.1", LIVE_PORT)); self.sock.settimeout(0.5)

    def forward(self):
        """UDP from the executor -> live channel, immediately."""
        while True:
            try: b, _ = self.sock.recvfrom(65536)
            except socket.timeout: continue
            except OSError: return
            try:
                m = json.loads(b); m["root"] = PREFIX.rstrip("/")
                if m.get("kind") == "status": m["link"] = dict(rtt_ms=self.rtt, clock_offset_s=self.offset)
                if m.get("kind") == "trial_done": self.kick.set()                 # send that trial now
                self.ch.send(m); self.n_fwd += 1; self.warned = False
            except (OSError, ValueError) as e:
                if not self.warned: print("live feed interrupted (reconnecting):", e); self.warned = True

    def ping(self):
        """Every 2 s: round trip + clock offset (server time - laptop time), smoothed over the fastest pings."""
        best, k = [], 0
        while True:
            time.sleep(2); k += 1
            try:
                t0 = time.time(); self.ch.send(dict(kind="ping", id=k)); r = self.ch.wait("pong", k, timeout=5); t1 = time.time()
                if r is None: self.rtt = None; continue
                rtt = t1 - t0; best = sorted(best + [(rtt, float(r[2]) - (t0 + t1) / 2)])[:5]
                self.rtt = round(1000 * rtt, 1); self.offset = sum(o for _, o in best) / len(best)
            except OSError:
                self.rtt = None


def selftest(host, opts, n_ping=20, mb=10):
    """Round trip on an open connection + bulk throughput (one `mb` MB file to runs/linktest/ on the server)."""
    ch = Channel("live", host, opts); rtts = []
    ch.send(dict(kind="ping", id=0)); ch.wait("pong", 0, timeout=15)           # opens the connection (login once)
    for k in range(1, n_ping + 1):
        t0 = time.time(); ch.send(dict(kind="ping", id=k)); r = ch.wait("pong", k, timeout=5)
        if r is not None: rtts.append(1000 * (time.time() - t0))
        time.sleep(0.05)
    ch.close()
    if not rtts: sys.exit("FAIL: no reply from hardware/live_recv.py on the server (is the repo at ~/grip there?)")
    rtts.sort(); p50, p95 = rtts[len(rtts) // 2], rtts[int(0.95 * (len(rtts) - 1))]
    b = Bulk(host, opts); data = os.urandom(mb << 20); t0 = time.time(); b.n = 1
    b.ch.send(dict(kind="file", path="linktest/blob.bin", size=len(data), id=1), data)
    r = b.ch.wait("ack", 1, timeout=120); dt = time.time() - t0; b.ch.close()
    if r is None or int(r[2]) != len(data): sys.exit("FAIL: test file not acknowledged by the server")
    mbs = mb / dt; trial_s = 5 / mbs
    print(f"round trip: median {p50:.1f} ms, p95 {p95:.1f} ms ({len(rtts)}/{n_ping} pings)")
    print(f"transfer:   {mb} MB in {dt:.2f} s = {mbs:.1f} MB/s  -> a 5 MB trial takes ~{trial_s:.1f} s")
    ok = p95 < 100 and trial_s < 8
    print("PASS" if ok else "WARN", "- live lag ~ half the round trip;",
          "fine for watching" if ok else "slow link: use a wired connection / check VPN; data is still safe, just later")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("GRIP_SERVER"), help="<user>@<server> (or env GRIP_SERVER)")
    ap.add_argument("--once", action="store_true"); ap.add_argument("--every", type=float, default=10, help="fallback scan [s]")
    ap.add_argument("--port", type=int, default=None, help="SSH port if not 22")
    ap.add_argument("--no-live", action="store_true", help="do not forward the live feed")
    ap.add_argument("--sim", action="store_true", help="send runs/sim/ (laptop sim sessions) to server runs/laptop_sim/")
    ap.add_argument("--selftest", action="store_true", help="measure the link (round trip, MB/s) and exit")
    a = ap.parse_args()
    global RUNS, STATE, PREFIX
    if a.sim: RUNS, PREFIX = HW / "runs" / "sim", "laptop_sim/"; STATE = RUNS / ".synced.json"
    if not a.host: sys.exit("give --host <user>@<server> or set GRIP_SERVER")
    opts = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"] + (["-o", f"Port={a.port}"] if a.port else [])
    RUNS.mkdir(exist_ok=True); state = load_state()
    t0 = time.time(); r = subprocess.run(["ssh", *opts, a.host, "true"], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"cannot reach the server without a password ({r.stderr.strip()[:200]}). Set up an SSH key first (see hardware/WORKFLOW.md).")
    print(f"server reachable (first login {time.time() - t0:.1f} s; from now on the connections stay open)")
    if a.selftest: selftest(a.host, opts); return
    bulk, kick, live = Bulk(a.host, opts), threading.Event(), None
    if not a.once and not a.no_live:
        try:
            live = Live(a.host, opts, kick)
        except OSError as e:
            print(f"live feed off: port {LIVE_PORT} busy ({e}); is another sync_runs.py running?")
        if live is not None:
            threading.Thread(target=live.forward, daemon=True).start(); threading.Thread(target=live.ping, daemon=True).start()
            print(f"live feed on: executor -> udp 127.0.0.1:{LIVE_PORT} -> server runs/LIVE.json")
    print(f"sending {RUNS} -> {a.host}:~/grip/hardware/runs  ({'once' if a.once else 'on trial_done + every %.0f s, Ctrl-C to stop' % a.every})")
    t_stat = time.time()
    try:
        while True:
            try:
                bulk.sync_once(state)
            except OSError as e:                         # network hiccup: never crash, retry soon
                print("send interrupted (will retry):", e); time.sleep(2); continue
            if a.once: break
            kick.wait(a.every); kick.clear()
            if live is not None and time.time() - t_stat > 60:
                t_stat = time.time(); print(f"  link: rtt {live.rtt} ms, {live.n_fwd} live messages forwarded")
    except KeyboardInterrupt:
        pass
    bulk.ch.close()
    if live is not None: live.ch.close(); live.sock.close()
    print("sync stopped; anything not sent yet goes next time")


if __name__ == "__main__":
    main()
