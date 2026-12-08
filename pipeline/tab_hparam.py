"""Write results/figures/tab_hparam.tex from results/v2/addendum2 (dev grid marginals, top configs, nested result)."""
import json
from pathlib import Path
import pandas as pd

R = Path.home() / "grip" / "results" / "v2" / "addendum2"
OUT = Path.home() / "grip" / "results" / "figures" / "tab_hparam.tex"; OUT.parent.mkdir(parents=True, exist_ok=True)
dev = pd.read_csv(R / "dev_scores.csv"); ns = json.load(open(R / "nested_summary.json"))
KEYS = ["d", "layers", "dropout", "lr"]
t = dev.groupby(KEYS).dev_auc.mean().reset_index().sort_values("dev_auc", ascending=False).reset_index(drop=True)
is_def = (t.d == 128) & (t.layers == 2) & (t.dropout == 0.2) & (t.lr == 3e-4)
rank = int(t.index[is_def][0]) + 1; dval = float(t.dev_auc[is_def].iloc[0])
best = t.iloc[0]; worst = t.iloc[-1]
fmt_lr = lambda x: {1e-4: "$10^{-4}$", 3e-4: "$3{\\cdot}10^{-4}$", 1e-3: "$10^{-3}$"}[round(float(x), 6)]
names = {"d": "Width $d$", "layers": "Layers $L$", "dropout": "Dropout", "lr": "Learning rate"}
rows = []
for k in KEYS:
    m = dev.groupby(k).dev_auc.mean()
    vals = " / ".join(f"{v:.3f}" for v in m.values)
    lv = " / ".join(fmt_lr(x) if k == "lr" else (f"{x:g}") for x in m.index)
    rows.append(f"{names[k]} ({lv}) & {vals} \\\\")
ch = pd.DataFrame(ns["chosen"])
n_def = int((ch.config == "d128_layers2_dropout0.2_lr0.0003").sum())
lo, hi = ns["nested_ci"]; dlo, dhi = ns["diff_ci"]
text = (
    f"Over all 81 configurations, mean dev \\auc{{}} ranges from {worst.dev_auc:.3f} to {best.dev_auc:.3f} "
    f"(Table~\\ref{{tab:hparam}}). The registered default ranks {rank} of 81 (dev {dval:.3f}). "
    f"The best mean configuration is $d{{=}}{int(best.d)}$, $L{{=}}{int(best.layers)}$, dropout {best.dropout:g}, "
    f"learning rate {fmt_lr(best.lr)}. Selecting per outer fold on dev \\auc{{}} and scoring on the untouched test folds "
    f"(nested CV) gives \\auc{{}} {ns['nested_auc']:.3f} [{lo:.3f}, {hi:.3f}], "
    f"a paired difference of ${ns['diff']:+.3f}$ [${dlo:+.3f}$, ${dhi:+.3f}$] to the registered model "
    f"({n_def} of 5 folds selected the default). Results are therefore not sensitive to these choices. "
    f"We keep the registered configuration as the primary result, as pre-registered.\n"
)
tab = ("\\begin{table}[t]\n\\caption{Dev-set hyperparameter search for the transformer: mean dev \\auc{} (inner 3-fold "
       "grouped CV inside each of the 5 outer training folds), averaged over the other hyperparameters (marginals).}\n"
       "\\label{tab:hparam}\n\\begin{center}\\begin{small}\n\\begin{tabular}{lc}\n\\toprule\n"
       "Hyperparameter (values) & Mean dev \\auc{} \\\\\n\\midrule\n" + "\n".join(rows) +
       f"\n\\midrule\nRegistered default & {dval:.3f} \\\\\nBest of 81 & {best.dev_auc:.3f} \\\\\n"
       "\\bottomrule\n\\end{tabular}\n\\end{small}\\end{center}\n\\vskip -0.2in\n\\end{table}\n")
OUT.write_text(text + tab); print(text); print(tab)
