"""Report figure for Appendix 'GRIP-Live': two scripted grasp trials of the hardware pipeline run in the MuJoCo twin.

  hardware/.venv-lr/bin/python -I hardware/sim/fig_live_sim.py SESSION_DIR HELD_IDX FAIL_IDX
  -> results/figures/fig_live_sim.pdf

Rows: scene camera (D415) and wrist camera (D435) of a held trial, then of a failed (perturbed) trial.
Columns: the last frame of each controller phase (hover, pregrasp, descend, close, lift, hold).
Labels: the automatic labels (vision = cube above the table from depth; stall = gripper stops partly open) and the
sim ground truth, as written by grasp_executor.py --sim.
"""
import json, sys
from pathlib import Path
import numpy as np, cv2
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
PHASES = ["hover", "pregrasp", "descend", "close", "lift", "hold"]


def frames(trial_dir, cam):
    cap = cv2.VideoCapture(str(trial_dir / f"{cam}.mp4")); out = []
    while True:
        ok, f = cap.read()
        if not ok: break
        out.append(f[..., ::-1])
    return out


def main():
    sess, i_held, i_fail = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    recs = {r["idx"]: r for r in map(json.loads, open(sess / "trials.jsonl"))}
    fig, ax = plt.subplots(4, len(PHASES), figsize=(12, 7.4))
    for row0, idx in [(0, i_held), (2, i_fail)]:
        td = sess / "trials" / f"{idx:04d}"; ticks = json.load(open(td / "frames.json"))["ticks"]
        ph = [t["phase"] for t in ticks]; r = recs[idx]; lab = r["label"]; p = r["pert"]
        for k, cam in enumerate(["d415", "d435"]):
            F = frames(td, cam)
            for j, name in enumerate(PHASES):
                last = max(i for i, x in enumerate(ph) if x == name)
                a = ax[row0 + k, j]; a.imshow(F[min(last, len(F) - 1)]); a.set_xticks([]); a.set_yticks([])
                if row0 == 0 and k == 0: a.set_title(name, fontsize=11)
            ax[row0 + k, 0].set_ylabel(("scene (D415)" if cam == "d415" else "wrist (D435)"), fontsize=10)
        held = "held" if lab["truth_held"] else "not held"
        txt = (f"Trial {'A' if row0 == 0 else 'B'}: offset dx {p['dx']*1000:+.0f} mm, dy {p['dy']*1000:+.0f} mm, "
               f"yaw {np.degrees(p['dyaw']):+.0f}$^\\circ$  |  auto label: vision {'held' if lab['vision_held'] else 'not held'}, "
               f"stall {'held' if lab['stall_held'] else 'not held'}  |  sim truth: {held}")
        ax[row0, 0].annotate(txt, (0, 1.02 if row0 else 1.22), xycoords="axes fraction", fontsize=10, ha="left", va="bottom")
    plt.tight_layout(h_pad=1.6)
    out = ROOT / "results/figures/fig_live_sim.pdf"; out.parent.mkdir(parents=True, exist_ok=True); fig.savefig(out, bbox_inches="tight"); fig.savefig(out.with_suffix(".png"), dpi=80, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    main()
