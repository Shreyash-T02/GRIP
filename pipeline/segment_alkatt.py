"""GRIP-FINAL-2 step 1: segment Alkatt CubeToBowl eval sets into grasp attempts.

Implements FINAL-2 §3 (commanded close / t_close), §4 (t0 + clamp flags), §5 (truncation flag,
label order with seed 467), §6 (cube-position groups via Hungarian matching of grasp poses).

Outputs (all in ~/grip):
  annotations/alkatt_attempts.csv   - one row per attempt; NO outcome information (safe to show in labeling)
  annotations/alkatt_triage.csv     - measured-aperture triage columns (D7: label aid only, hidden while labeling)
  annotations/alkatt_positions.csv  - per (set, block) median grasp pose + assigned group
  splits/protocol.json              - parameters + thresholds + position matching (status: draft until pilot freeze)

Reads joint data only (parquet), never video.
"""
import glob, hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment

ROOT = Path.home() / "grip"
PROBE = ROOT / "datasets" / "probe"
SETS = {  # short name -> (folder, revision sha8, positions family)
    "actS":   ("Alkatt__eval_act_so101_CubeToBowl_ASN_FORMAL_SEEN_POSITIONS_20251120", "66357121", "S"),
    "smolS":  ("Alkatt__eval_smolvla_so101_CubeToBowl_ASN_FORMAL_SEEN_POSITIONS_20251120", "62060f74", "S"),
    "actU":   ("Alkatt__eval_act_so101_CubeToBowl_ASN_FORMAL_UNSEEN_POSITIONS_20251121", "4e9ee1d7", "U"),
    "act100U": ("Alkatt__eval_act_100k_so101_CubeToBowl_ASN_FORMAL_UNSEEN_POSITIONS_20251121", "ae35c314", "U"),
}
PAIRS = [("actS", "smolS"), ("actU", "act100U")]  # reference set first

P = dict(  # FINAL-2 parameters (may change ONCE at pilot, then frozen)
    fps=30, seed=467,
    t0_offset_s=2.0, delta_s=0.3, outcome_window_s=4.0, hold_s=1.0,
    hyst_hi_frac=0.60, hyst_lo_frac=0.35,   # thresholds = closed + frac*(open-closed), per set
    min_closed_s=0.3, min_open_fr=5,
    settle_win_fr=5, settle_tol=1.0, settle_max_s=1.0,
    short_window_flag_s=0.5, block_size=10, match_factor=3.0,
)
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def load(folder):
    files = sorted(glob.glob(str(PROBE / folder / "data/chunk-000/*.parquet")))
    d = pd.concat([pd.read_parquet(f, columns=["episode_index", "frame_index", "index", "timestamp",
                                               "action", "observation.state"]) for f in files])
    return d.sort_values(["episode_index", "frame_index"]).reset_index(drop=True)


def full_sha(folder):
    m = PROBE / folder / ".cache/huggingface/download/meta/info.json.metadata"
    return m.read_text().split()[0] if m.exists() else None


def segment_episode(a, s, lo, hi, p):
    """Return list of attempts from commanded gripper a (and measured s, for triage only)."""
    fps = p["fps"]; n = len(a)
    min_closed = int(round(p["min_closed_s"] * fps))
    # hysteresis state: open when > hi, closed when < lo
    state = np.zeros(n, dtype=np.int8)  # 1 = open, 0 = closed
    cur = 1 if a[0] > hi else 0
    for i in range(n):
        if cur == 0 and a[i] > hi: cur = 1
        elif cur == 1 and a[i] < lo: cur = 0
        state[i] = cur
    out = []
    i = 0
    while i < n:
        if state[i] == 1:
            o0 = i
            while i < n and state[i] == 1: i += 1
            o1 = i  # first closed frame (crossing below lo)
            if o1 >= n or (o1 - o0) < p["min_open_fr"]:
                continue
            c1 = o1
            while c1 < n and state[c1] == 0: c1 += 1
            if c1 - o1 < min_closed and c1 < n:
                continue  # closed blip
            # t_close: commanded value settled
            w, tol = p["settle_win_fr"], p["settle_tol"]
            tc, fallback = None, False
            for j in range(o1, min(n - w, o1 + int(p["settle_max_s"] * fps)) + 1):
                seg = a[j:j + w]
                if seg.max() - seg.min() < tol:
                    tc = j; break
            if tc is None:
                tc = min(o1 + int(p["settle_max_s"] * fps), n - 1); fallback = True
            out.append(dict(open_start=o0, close_cross=o1, t_close=tc, closed_until=c1,
                            settle_fallback=fallback, closed_too_short_at_end=(c1 - o1 < min_closed)))
        else:
            i += 1
    return out


def main():
    p = P; fps = p["fps"]
    rows, triage, pose_rows, thr = [], [], [], {}
    for short, (folder, sha8, fam) in SETS.items():
        d = load(folder)
        sha = full_sha(folder)
        assert sha and sha.startswith(sha8), (short, sha)
        A = np.stack(d.action.values); S = np.stack(d["observation.state"].values)
        closed_lvl, open_lvl = np.percentile(A[:, 5], 5), np.percentile(A[:, 5], 95)
        lo = closed_lvl + p["hyst_lo_frac"] * (open_lvl - closed_lvl)
        hi = closed_lvl + p["hyst_hi_frac"] * (open_lvl - closed_lvl)
        thr[short] = dict(revision=sha, closed_level=round(float(closed_lvl), 3), open_level=round(float(open_lvl), 3),
                          T_lo=round(float(lo), 3), T_hi=round(float(hi), 3))
        for e, idx in d.groupby("episode_index").indices.items():
            a, st = A[idx, 5], S[idx, 5]
            ep_len = len(idx)
            atts = segment_episode(a, st, lo, hi, p)
            for k, at in enumerate(atts):
                tc = at["t_close"]
                t0_nom = tc - int(round(p["t0_offset_s"] * fps))
                t0 = max(t0_nom, at["open_start"], 0)
                act_end = min(tc + int(round(p["delta_s"] * fps)), ep_len - 1)
                win_end = tc + int(round(p["outcome_window_s"] * fps))
                aid = f"{short}_e{e:03d}_a{k}"
                rows.append(dict(
                    attempt_id=aid, set=short, revision=sha8, family=fam, episode_index=int(e),
                    block=int(e) // p["block_size"], attempt_k=k, n_attempts_in_ep=len(atts), ep_len=ep_len,
                    open_start=at["open_start"], close_cross=at["close_cross"], t_close=tc, t0=t0,
                    act_end=act_end, outcome_end=min(win_end, ep_len - 1),
                    t0_clamped=bool(t0 > t0_nom), t0_clamp_reason=("open_start" if t0 == at["open_start"] and t0 > t0_nom
                                                                    else "episode_start" if t0 == 0 and t0 > t0_nom else ""),
                    pre_window_s=round((tc - t0) / fps, 3), short_window_flag=bool((tc - t0) / fps < p["short_window_flag_s"]),
                    window_truncated=bool(win_end > ep_len - 1), settle_fallback=at["settle_fallback"],
                    t0_timestamp=float(d.timestamp.iloc[idx[t0]]), t_close_timestamp=float(d.timestamp.iloc[idx[tc]]),
                    t0_global_index=int(d["index"].iloc[idx[t0]]),
                ))
                # triage only (D7): measured aperture over [t_close+0.3s, t_close+1.3s]
                h0, h1 = tc + int(0.3 * fps), min(tc + int(1.3 * fps), ep_len)
                hold = float(np.median(st[h0:h1])) if h1 > h0 else np.nan
                cmd = float(np.median(a[h0:h1])) if h1 > h0 else np.nan
                triage.append(dict(attempt_id=aid, triage_hold_obs=hold, triage_hold_cmd=cmd, triage_gap=hold - cmd))
            # grasp pose for position matching: commanded pose at first attempt's t_close
            if atts:
                pose_rows.append(dict(set=short, family=fam, episode_index=int(e), block=int(e) // p["block_size"],
                                      **{j: float(A[idx[atts[0]["t_close"]], ji]) for ji, j in enumerate(JOINTS[:5])}))

    att = pd.DataFrame(rows); tri = pd.DataFrame(triage); poses = pd.DataFrame(pose_rows)
    # heuristic triage guess (hidden during labeling): fingers blocked by cube -> measured > commanded
    tri["triage_guess"] = np.where(tri.triage_gap > 3.0, "holding", "empty")

    # ---- §6 position groups ----
    J5 = JOINTS[:5]
    blk = poses.groupby(["set", "family", "block"])[J5].median().reset_index()
    spread = poses.groupby(["set", "block"])[J5].std().mean(axis=1).median()
    thresh = p["match_factor"] * spread * np.sqrt(len(J5))  # distance scale for 5-D Euclidean
    blk["group"] = None; match_log = []
    for ref, oth in PAIRS:
        R = blk[blk.set == ref].sort_values("block"); O = blk[blk.set == oth].sort_values("block")
        C = np.linalg.norm(R[J5].values[:, None, :] - O[J5].values[None, :, :], axis=2)
        ri, oi = linear_sum_assignment(C)
        fam = SETS[ref][2]
        for r, o in zip(ri, oi):
            rb, ob, dist = int(R.block.iloc[r]), int(O.block.iloc[o]), float(C[r, o])
            ok = dist < thresh
            # amendment A1 (see protocol.json changes): merge by block index within a pair, the conservative
            # (leak-safe) direction; pose distance is logged as evidence only.
            blk.loc[(blk.set == ref) & (blk.block == rb), "group"] = f"{fam}{rb + 1:02d}"
            blk.loc[(blk.set == oth) & (blk.block == rb), "group"] = f"{fam}{rb + 1:02d}"
            match_log.append(dict(ref=ref, ref_block=rb, other=oth, other_block=ob, dist=round(dist, 2),
                                  same_position=bool(ok), same_block_index=(rb == ob)))
    att = att.merge(blk[["set", "block", "group"]], on=["set", "block"], how="left")
    # video/data length check (sources audit): smolS ep32 video span is 50 frames longer than its data -> alignment unverified
    sys.path.insert(0, str(Path(__file__).parent)); import grip_video as gv
    bad = set()
    for s_ in SETS:
        e = gv.episodes(s_)
        for c in gv.CAMS:
            k = f"videos/observation.images.{c}"
            dd = ((e[k + "/to_timestamp"] - e[k + "/from_timestamp"]) * p["fps"] - e.length).abs()
            bad |= {(s_, int(i)) for i in dd[dd >= 1.01].index}
    att["video_mismatch"] = [(s_, e_) in bad for s_, e_ in zip(att.set, att.episode_index)]
    assert att.group.notna().all(), "attempt without group"

    # ---- §5 label order: shuffle episodes within set (seed 467), interleave sets ----
    rng = np.random.default_rng(p["seed"])
    orders = {s: rng.permutation(sorted(att[att.set == s].episode_index.unique())) for s in SETS}
    seq, r = [], 0
    while any(r < len(o) for o in orders.values()):
        for s in SETS:
            if r < len(orders[s]): seq.append((s, int(orders[s][r])))
        r += 1
    rank = {k: i for i, k in enumerate(seq)}
    att["label_rank"] = [rank[(s, e)] for s, e in zip(att.set, att.episode_index)]
    att = att.sort_values(["label_rank", "attempt_k"]).reset_index(drop=True)

    # ---- write ----
    (ROOT / "annotations").mkdir(exist_ok=True); (ROOT / "splits").mkdir(exist_ok=True)
    att.to_csv(ROOT / "annotations/alkatt_attempts.csv", index=False)
    tri.to_csv(ROOT / "annotations/alkatt_triage.csv", index=False)
    blk.to_csv(ROOT / "annotations/alkatt_positions.csv", index=False)
    src = Path(__file__).read_bytes()
    proto = dict(protocol="GRIP-FINAL-2", status="draft (freeze after pilot, §5)", written=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                 segmenter=dict(path=str(Path(__file__)), sha256=hashlib.sha256(src).hexdigest()),
                 params=p, thresholds=thr, position_match=dict(within_block_spread=round(float(spread), 3),
                                                               threshold=round(float(thresh), 3), pairs=match_log),
                 camera=None, changes=[])
    pj = ROOT / "splits/protocol.json"
    if pj.exists():
        old = json.loads(pj.read_text())
        if old.get("status", "").startswith("frozen"):
            sys.exit("protocol.json is frozen; refusing to overwrite")
        proto["camera"] = old.get("camera"); proto["changes"] = old.get("changes", [])
        for k_ in ("labeling",): 
            if k_ in old: proto[k_] = old[k_]
    if not any(c.get("id") == "A1" for c in proto["changes"]):
        proto["changes"].append(dict(id="A1", when=time.strftime("%Y-%m-%d %H:%M:%S %Z"), section="FINAL-2 §6",
            status="proposed, awaiting owner approval",
            change="groups = block index within each set pair (26 groups) instead of pose-threshold matching (37 groups)",
            why="Hungarian matching pairs every block with its same index (26/26) but cross-policy grasp poses differ "
                "(SmolVLA lift -10, elbow +13), so pose can't confirm identity; splitting is the leak-prone direction, merging is conservative"))
    pj.write_text(json.dumps(proto, indent=2, default=str))

    # ---- summary ----
    print("thresholds:", json.dumps(thr))
    g = att.groupby("set")
    print(pd.DataFrame(dict(episodes=g.episode_index.nunique(), attempts=g.size(),
                            eps_0_att=pd.Series({s: 130 - att[att.set == s].episode_index.nunique() for s in SETS}),
                            mean_per_ep=g.size() / g.episode_index.nunique(),
                            max_per_ep=g.n_attempts_in_ep.max(),
                            clamped=g.t0_clamped.sum(), short_win=g.short_window_flag.sum(),
                            truncated=g.window_truncated.sum(), settle_fb=g.settle_fallback.sum())).round(2).to_string())
    print("attempts-per-episode distribution:", att.drop_duplicates(["set", "episode_index"]).n_attempts_in_ep.value_counts().sort_index().to_dict())
    print(f"position match: spread={spread:.2f} thresh={thresh:.2f}")
    ml = pd.DataFrame(match_log)
    print(ml.groupby("other").agg(matched=("same_position", "sum"), same_index=("same_block_index", "sum"),
                                  max_dist=("dist", "max")).to_string())
    print(ml[~ml.same_position | ~ml.same_block_index].to_string() if (~ml.same_position | ~ml.same_block_index).any() else "all blocks matched by index")
    print("groups:", att.group.nunique(), "| triage guess (hidden):", tri.triage_guess.value_counts().to_dict())


if __name__ == "__main__":
    main()
