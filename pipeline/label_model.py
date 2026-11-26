"""Combine the automatic annotators into one label per attempt (round v2): Dawid-Skene with abstentions.

Inputs (one vote per attempt each; 'uncertain' = abstain):
  annotations/gripper_rule.csv   rule in {success, fail, uncertain}
  annotations/vision_rule.csv    rule in {success, fail, uncertain}
  annotations/timing_rule.csv    rule in {success, fail, uncertain}
Target v2 (owner decision 2026-11-25): "held" = the close ends with the cube held >= 1 s within 4 s, over ALL
eligible closes (fail = everything else, including closes away from the cube). Exclusions are mechanical only,
the same as the midterm auto rule: window_truncated (episode ends before t_close + 4 s) or video_mismatch.
Model: binary latent y in {fail, success}; each annotator j has its own 2x2 confusion matrix; class prior pi.
EM from majority-vote init, abstentions skipped, add-one smoothing. Labels never read here: unsupervised.
Output label = argmax posterior if posterior >= CONF, else 'uncertain' (excluded from training, counted in report).
Output: annotations/labels_v2_auto.csv (+ label_model_params.json)
"""
import json
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path.home() / "grip"; ANN = ROOT / "annotations"; FPS = 30
CONF = 0.90
SOURCES = {"gripper": "gripper_rule.csv", "vision": "vision_rule.csv", "timing": "timing_rule.csv"}
CLS = ["fail", "success"]


def dawid_skene(V, iters=100):
    """V: (n, J) ints in {-1 abstain, 0 fail, 1 success}. Returns posterior P(y=1) (n,), confusions (J,2,2), prior."""
    n, J = V.shape
    obs = V >= 0
    mv = np.where(obs, V, 0).sum(1) / np.maximum(obs.sum(1), 1)
    q = np.where(obs.any(1), mv, 0.5)                                  # P(y=1)
    for _ in range(iters):
        T = np.stack([1 - q, q], 1)                                     # (n,2)
        pi = T.mean(0)
        C = np.ones((J, 2, 2))                                          # C[j, true, vote], add-one
        for j in range(J):
            for v in (0, 1):
                C[j, :, v] += T[V[:, j] == v].sum(0)
        C /= C.sum(2, keepdims=True)
        logp = np.log(pi)[None].repeat(n, 0)
        for j in range(J):
            m = obs[:, j]
            logp[m] += np.log(C[j][:, V[m, j]]).T
        p = np.exp(logp - logp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        if np.abs(p[:, 1] - q).max() < 1e-7:
            q = p[:, 1]; break
        q = p[:, 1]
    return q, C, pi


def main():
    att = pd.read_csv(ANN / "alkatt_attempts.csv")
    df = att[["attempt_id", "set", "group", "window_truncated", "video_mismatch"]].copy()
    for k, f in SOURCES.items():
        s = pd.read_csv(ANN / f)
        df = df.merge(s[["attempt_id", "rule"]].rename(columns={"rule": k}), on="attempt_id", how="left")
    df["exclude_reason"] = np.where(df.window_truncated.astype(bool), "truncated",
                           np.where(df.video_mismatch.astype(bool), "video_mismatch", ""))
    keep = df.exclude_reason == ""
    J = list(SOURCES)
    V = np.stack([df.loc[keep, j].map({"fail": 0, "success": 1}).fillna(-1).astype(int).values for j in J], 1)
    q, C, pi = dawid_skene(V)
    df["p_success"] = np.nan; df.loc[keep, "p_success"] = q
    df["label"] = "exclude"
    lab = np.where(q >= CONF, "success", np.where(q <= 1 - CONF, "fail", "uncertain"))
    df.loc[keep, "label"] = lab
    df.to_csv(ANN / "labels_v2_auto.csv", index=False)
    params = {"conf": CONF, "prior_success": float(pi[1]),
              "confusion[true][vote]": {j: C[i].round(4).tolist() for i, j in enumerate(J)}}
    json.dump(params, open(ANN / "label_model_params.json", "w"), indent=1)
    print(df.label.value_counts().to_dict()); print(df.exclude_reason.value_counts().to_dict()); print(json.dumps(params, indent=1))


if __name__ == "__main__":
    main()
