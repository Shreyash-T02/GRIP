"""Server side: check grasp sessions as the laptop's sync_runs.py delivers them.

  python hardware/watch_runs.py                 # summary of every session in hardware/runs/
  python hardware/watch_runs.py --follow        # keep watching; print each new trial and any problem
  python hardware/watch_runs.py --sim           # the same for sim sessions (runs/sim/)
  python hardware/watch_runs.py --laptop-sim    # sim sessions run on the laptop (sync_runs.py --sim -> runs/laptop_sim/)
  python hardware/watch_runs.py --live          # live status of the running session (sync_runs.py live feed), on every change

Per trial it flags what would make the data unusable or the labels suspect:
  - vision label undecided (object pixels in the 250-300 dead band), or vision and stall labels disagree;
  - recording missing / incomplete (no mp4, no frames.json, too few ticks), dropped camera frames;
  - recorder ticks slow enough to matter (p99 > 15 ms);
  - very long trials (> 90 s: probably a human reset or a hang).
Read-only: it never changes the runs.
"""
import argparse, json, sys, time
sys.stdout.reconfigure(line_buffering=True)      # --follow output shows up immediately (also when piped)
from pathlib import Path

HW = Path(__file__).resolve().parent


def trial_issues(sess, r):
    L, out = r.get("label", {}), []
    if L.get("vision_held") is None: out.append(f"vision undecided (obj px {L.get('n_obj')})")
    elif not L.get("agree", True): out.append(f"vision {L['vision_held']} vs stall {L.get('stall_held')} (grip {L.get('grip_hold', 0):+.2f})")
    rec = r.get("recording")
    tdir = sess / "trials" / f"{r['idx']:04d}"
    if rec is not None:
        if not tdir.is_dir(): out.append("recording not synced yet")
        else:
            if not (tdir / "frames.json").exists(): out.append("no frames.json")
            mp4 = list(tdir.glob("*.mp4"))
            if not mp4 or min(p.stat().st_size for p in mp4) < 10_000: out.append("mp4 missing/empty")
            if (tdir / "frames.json").exists():
                fr = json.loads((tdir / "frames.json").read_text())
                bad = sum(any(v != "ok" for v in t["cams"].values()) for t in fr["ticks"])
                if bad: out.append(f"{bad} ticks with camera errors")
        if rec.get("n_ticks", 0) < 100: out.append(f"only {rec.get('n_ticks')} ticks")
        if rec.get("tick_ms_p99", 0) > 15: out.append(f"recorder slow (p99 {rec['tick_ms_p99']:.0f} ms)")
    if r.get("t1") and r.get("t0") and r["t1"] - r["t0"] > 90: out.append(f"long trial ({r['t1'] - r['t0']:.0f} s)")
    return out


def load(sess):
    f = sess / "trials.jsonl"; recs = []
    if f.exists():
        for line in f.read_text().splitlines():
            try: recs.append(json.loads(line))
            except Exception: pass
    return recs


def summary(sess, recs):
    L = [r["label"] for r in recs]; n = len(recs)
    held = sum(bool(l.get("vision_held")) for l in L); und = sum(l.get("vision_held") is None for l in L)
    agree = sum(bool(l.get("agree")) for l in L); flagged = sum(bool(trial_issues(sess, r)) for r in recs)
    dur = [r["t1"] - r["t0"] for r in recs if r.get("t1")]
    s = (f"{sess.name}: {n} trials, held {held} ({100 * held / max(n, 1):.0f}%), undecided {und}, "
         f"vision=stall {agree}/{n}, flagged {flagged}")
    if dur: s += f", {sum(dur) / len(dur):.0f} s/trial"
    if "truth_held" in (L[0] if L else {}): s += f", vision=truth {sum(l['vision_held'] == l['truth_held'] for l in L)}/{n}"
    return s


def live(root, every=0.2):
    """Print the live feed (runs/LIVE.json, written by live_recv.py) on every change; warn if it goes stale."""
    f, last, t_seen = HW / "runs" / "LIVE.json", None, 0
    print(f"watching {f}  (image: runs/<session>/live_d415.jpg; events: runs/<session>/live_events.log; Ctrl-C stops)")
    while True:
        try:
            st = f.stat().st_mtime
            if st != t_seen:
                t_seen = st; L = json.loads(f.read_text())
                key = (f"{L.get('session')}  {str(L.get('state')):<8} trial {L.get('trial')}  phase {str(L.get('phase')):<9}"
                       f"  done {L.get('trials_done')}/{L.get('info', {}).get('n')}  held(vision) {L.get('held_vision')}  resets {L.get('resets')}"
                       + (f"  | {L['message']}" if L.get("message") else ""))
                bad = {k: v for k, v in (L.get("cams") or {}).items() if v != "ok"}
                if bad: key += f"  !! camera {bad}"
                if key != last:
                    print(f"{L.get('t_str')}  {key}   [lag {L.get('lag_ms', '?')} ms, rtt {L.get('link_rtt_ms', '?')} ms]"); last = key
            elif last not in (None, "none", "stale"):
                age = time.time() - st
                if age > 5 and '  ended' not in last and '  stopped' not in last:
                    print(f"!! no update for {age:.0f} s (feed down, sync_runs stopped or laptop asleep)"); last = "stale"
        except FileNotFoundError:
            if last != "none": print("no live feed yet (start sync_runs.py on the laptop)"); last = "none"
        except (json.JSONDecodeError, OSError):
            pass
        time.sleep(every)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--follow", action="store_true"); ap.add_argument("--sim", action="store_true")
    ap.add_argument("--every", type=float, default=10); ap.add_argument("--live", action="store_true")
    ap.add_argument("--laptop-sim", action="store_true")
    a = ap.parse_args(); root = HW / "runs" / ("sim" if a.sim else "laptop_sim" if a.laptop_sim else "")
    if a.live:
        try: live(root)
        except KeyboardInterrupt: return
    seen = {}
    while True:
        for sess in sorted(root.glob("grasp_*")):
            recs = load(sess); k = seen.get(sess.name)
            if k is None and not a.follow: print(summary(sess, recs)); seen[sess.name] = len(recs); continue
            start = 0 if k is None else k
            if k is None: print(summary(sess, recs))
            for r in recs[start if k is not None else len(recs):]:
                L, iss = r["label"], trial_issues(sess, r)
                print(f"  {sess.name} [{r['idx']:04d}] held {L.get('vision_held')}  " + ("OK" if not iss else "CHECK: " + "; ".join(iss)))
            seen[sess.name] = len(recs)
        if not a.follow: break
        time.sleep(a.every)


if __name__ == "__main__":
    try: main()
    except KeyboardInterrupt: pass
