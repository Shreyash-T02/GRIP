"""Download pinned Alkatt sources into ~/grip/datasets/<set>@<sha8> (immutable). Stage 1: meta/data/README + video file-000; stage 2: all."""
import sys, json, time
from pathlib import Path
from huggingface_hub import snapshot_download
SETS = {"actS": ("eval_act_so101_CubeToBowl_ASN_FORMAL_SEEN_POSITIONS_20251120", "66357121f6e07ebbbb5ab9bd2e36cd65b4f3dd37"),
        "smolS": ("eval_smolvla_so101_CubeToBowl_ASN_FORMAL_SEEN_POSITIONS_20251120", "62060f742a0f7a9b7b5778d9d36512368b22444d"),
        "actU": ("eval_act_so101_CubeToBowl_ASN_FORMAL_UNSEEN_POSITIONS_20251121", "4e9ee1d7510dfc52ed3d1becbb707ae4eb5d09cf"),
        "act100U": ("eval_act_100k_so101_CubeToBowl_ASN_FORMAL_UNSEEN_POSITIONS_20251121", "ae35c31473606c2fd9b11e8aa2e3aac1e213c886")}
stage = sys.argv[1]
pat = ["README.md", ".gitattributes", "meta/**", "data/**", "videos/*/chunk-000/file-000.mp4"] if stage == "1" else None
for k, (name, sha) in SETS.items():
    t = time.time()
    p = snapshot_download(f"Alkatt/{name}", repo_type="dataset", revision=sha, allow_patterns=pat,
                          local_dir=Path.home() / f"grip/datasets/{k}@{sha[:8]}", max_workers=4)
    print(time.strftime("%H:%M:%S"), "stage", stage, k, "done in %.0fs" % (time.time() - t), p, flush=True)
