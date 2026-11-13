#!/usr/bin/env python
"""Train (3 seeds) and evaluate one configuration, then the benchmark claim vs. published values and the ablation table.

Usage: python scripts/01_train_eval.py --ablation full|no_edge|no_csaf|no_tricks [--seeds 0,1,2] [--reuse-ckpt] [--smoke]"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamsfnet.cli import parse

def _extra(p):
    p.add_argument("--ablation", default="full", choices=["full", "no_edge", "no_csaf", "no_tricks"])
    p.add_argument("--seeds", default="0,1,2")
    p.add_argument("--reuse-ckpt", action="store_true", help="evaluate existing checkpoints (local or Hugging Face) instead of retraining")
_a = parse(__doc__, _extra)
os.environ["BAMSF_ABLATION"] = _a.ablation
os.environ["BAMSF_SEEDS"] = _a.seeds
if _a.reuse_ckpt:
    os.environ["BAMSF_REUSE_CKPT"] = "1"

from bamsfnet.common import *     # runs the data/model setup of the notebook (sections 1-8)

# ============================================================
# 11. MULTI-SEED RUN: train + evaluate every seed in CFG.SEEDS
# ============================================================
try:
    del model                      # the demo model from the model cell is not needed
except NameError:
    pass
if torch.cuda.is_available():
    torch.cuda.empty_cache()

PUSH_DIR = os.path.join(CFG.RESULTS_DIR, "kaggle_push")
all_seed_results = []
training_times = []
for seed in CFG.SEEDS:
    set_run(seed)
    done_csv = os.path.join(PUSH_DIR, f"final_results_{CFG.RUN_TAG}.csv")
    if CFG.SKIP_DONE_SEEDS and os.path.exists(done_csv):
        print(f"\n=== seed {seed}: results already in the Kaggle dataset -> skipping (resume) ===")
        all_seed_results.append(pd.read_csv(done_csv))
        continue
    print(f"\n=================== seed {seed}: TRAINING ({CFG.EPOCHS} epochs) ===================")
    t0 = time.time()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    ckpt = try_reuse_checkpoint(seed) if os.environ.get("BAMSF_REUSE_CKPT") == "1" else None
    if ckpt:
        print(f"seed {seed}: reusing existing checkpoint {ckpt} (no training)")
    else:
        ckpt = train_one_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    train_min = (time.time() - t0) / 60
    if os.environ.get("BAMSF_REUSE_CKPT") == "1" and train_min < 0.5:
        train_min = float("nan")      # checkpoint was reused, nothing was trained
    training_times.append({"recipe": CFG.RECIPE, "seed": seed, "train_minutes": round(train_min, 1),
                           "epochs": CFG.EPOCHS, "gpu": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")})
    print(f"seed {seed}: training took {train_min:.1f} min on {training_times[-1]['gpu']}")
    print(f"=================== seed {seed}: EVALUATING ===================")
    all_seed_results.append(evaluate_one_seed(seed, ckpt))
    print(f"seed {seed} finished (training + evaluation) in {(time.time() - t0) / 60:.1f} min")

per_seed_df = pd.concat(all_seed_results, ignore_index=True)
per_seed_df = per_seed_df[per_seed_df["seed"].isin(CFG.SEEDS)]
print("\nPer-seed results:")
print(per_seed_df[["seed", "dataset", "dice", "dice_no_tta", "iou"]].to_string(index=False))

if training_times:
    tt = pd.DataFrame(training_times)
    print("\nTraining time per run:\n" + tt.to_string(index=False))
    print(f"mean training time: {tt['train_minutes'].mean():.1f} min per run")
    stage_push(tt, f"training_time_{CFG.RECIPE}.csv", kaggle_title="", message="training time per run", tagged=False)
# ============================================================
# 12. BENCHMARK CLAIM: mean ± std over seeds vs published SOTA
# ============================================================
# Published numbers (PraNet protocol, no TTA). Update if you compare to a newer paper.
LITERATURE = {
    "PraNet (2020)":       {"Kvasir-SEG": 0.898, "CVC-ColonDB": 0.709, "ETIS-LaribPolypDB": 0.628},
    "HarDNet-MSEG (2021)": {"Kvasir-SEG": 0.912, "CVC-ColonDB": 0.731, "ETIS-LaribPolypDB": 0.677},
    "Polyp-PVT (2023)":    {"Kvasir-SEG": 0.917, "CVC-ColonDB": 0.808, "ETIS-LaribPolypDB": 0.787},
    "ADSNet (2024)":       {"Kvasir-SEG": 0.920, "CVC-ColonDB": 0.815, "ETIS-LaribPolypDB": 0.798},
}
SOTA_NAME = "ADSNet (2024)"          # the strongest baseline in the table

try:
    from scipy import stats
except Exception:
    stats = None

def verdict(values, ref):
    # Fixed rules, decided BEFORE looking at results:
    #   BEATEN               - every seed above SOTA and (mean - std) above SOTA
    #   BEATEN ON AVERAGE    - mean above SOTA, but not every seed / not by more than 1 std
    #   COMPARABLE           - mean below SOTA but within 1 std of it
    #   NOT BEATEN           - mean more than 1 std below SOTA
    v = np.asarray(values, dtype=float)
    mean, std = v.mean(), (v.std(ddof=1) if len(v) > 1 else float("nan"))
    n_above = int((v > ref).sum())
    if len(v) > 1 and n_above == len(v) and mean - std > ref:
        return "BEATEN", mean, std, n_above
    if mean > ref:
        return "BEATEN ON AVERAGE", mean, std, n_above
    if len(v) > 1 and mean + std >= ref:
        return "COMPARABLE", mean, std, n_above
    return "NOT BEATEN", mean, std, n_above

claim_rows = []
for dataset in ["Kvasir-SEG", "CVC-ColonDB", "ETIS-LaribPolypDB"]:
    ref = LITERATURE[SOTA_NAME][dataset]
    d = per_seed_df[per_seed_df["dataset"] == dataset]
    for setting, col in [("with TTA", "dice"), ("no TTA (like-for-like)", "dice_no_tta")]:
        v, mean, std, n_above = verdict(d[col].values, ref)
        p = float("nan")
        if stats is not None and len(d) > 1:
            p = stats.ttest_1samp(d[col].values, ref, alternative="greater").pvalue
        claim_rows.append({
            "dataset": dataset, "setting": setting, "n_seeds": len(d),
            "ours_mean": round(mean, 4), "ours_std": round(std, 4) if std == std else std,
            f"{SOTA_NAME}": ref, "margin": round(mean - ref, 4),
            "seeds_above_sota": f"{n_above}/{len(d)}",
            "one_sided_p": round(p, 4) if p == p else p,
            "verdict": v,
        })
claim_df = pd.DataFrame(claim_rows)
print(f"\nBenchmark claim vs {SOTA_NAME} ({CFG.RECIPE}, seeds {list(CFG.SEEDS)}):")
print(claim_df.to_string(index=False))

# Paper-ready table: every published model + ours as mean ± std
paper_rows = [{"model": m, **{k: f"{v:.3f}" for k, v in s.items()}} for m, s in LITERATURE.items()]
for setting, col in [("TTA", "dice"), ("no TTA", "dice_no_tta")]:
    row = {"model": f"BAMSF-Net (ours, {setting})"}
    for dataset in ["Kvasir-SEG", "CVC-ColonDB", "ETIS-LaribPolypDB"]:
        v = per_seed_df.loc[per_seed_df["dataset"] == dataset, col]
        row[dataset] = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"
    paper_rows.append(row)
paper_df = pd.DataFrame(paper_rows)
print("\nPaper table (mean Dice; ours = mean ± std over seeds):")
print(paper_df.to_string(index=False))

stage_push(claim_df, f"benchmark_claim_{CFG.RECIPE}.csv",
           kaggle_title="BAMSF-Net Polyp Seg — Benchmark Claim",
           message=f"stage4: benchmark claim over seeds {list(CFG.SEEDS)}", tagged=False)
stage_push(paper_df, f"paper_table_{CFG.RECIPE}.csv",
           kaggle_title="BAMSF-Net Polyp Seg — Paper Table",
           message="stage4: paper table", tagged=False)

n_beaten = (claim_df[claim_df["setting"].str.startswith("no TTA")]["verdict"] == "BEATEN").sum()
print(f"\nLike-for-like (no TTA): {n_beaten}/3 datasets meet the strict BEATEN rule.")
# ============================================================
# 13. ABLATION TABLE: every configuration with results so far vs the full model
# ============================================================
# Each ablation run pushes final_results_<tag>_seed<k>.csv. This cell gathers all
# of them from the Kaggle dataset folder, so it works whether 1 or all 3 ablations
# have been run. Each ablation is compared with the full model by a two-sided
# Welch t-test over seeds. With 3 seeds per side the test has little power, so
# report the effect size (delta) alongside p.
try:
    from scipy import stats as _st
except Exception:
    _st = None

ABLATION_ROWS = [  # (label for the paper, file tag)
    ("BAMSF-Net (full)",            "improved"),
    ("w/o boundary (edge) head",    "abl_no_edge"),
    ("w/o CSAF attention fusion",   "abl_no_csaf"),
    ("w/o training recipe",         "abl_no_tricks"),
]
DATASETS = ["Kvasir-SEG", "CVC-ColonDB", "ETIS-LaribPolypDB"]

def _load(tag):
    dfs = [pd.read_csv(f) for f in sorted(glob.glob(os.path.join(PUSH_DIR, f"final_results_{tag}_seed*.csv")))]
    if not dfs:
        return None
    d = pd.concat(dfs, ignore_index=True)
    return d[d["seed"].isin(CFG.SEEDS)]

results = {tag: _load(tag) for _, tag in ABLATION_ROWS}
full = results["improved"]
assert full is not None and len(full), "Full-model results (tag 'improved') not found in the Kaggle dataset."

long_rows, table_rows = [], []
for label, tag in ABLATION_ROWS:
    d = results[tag]
    if d is None or not len(d):
        print(f"(not run yet) {label}")
        continue
    row = {"configuration": label, "n_seeds": d["seed"].nunique()}
    for ds in DATASETS:
        for col, setting in [("dice_no_tta", "no TTA"), ("dice", "TTA")]:
            v = d.loc[d["dataset"] == ds, col].values
            f = full.loc[full["dataset"] == ds, col].values
            delta = v.mean() - f.mean()
            p = float("nan")
            if tag != "improved" and _st is not None and len(v) > 1 and len(f) > 1:
                p = float(_st.ttest_ind(v, f, equal_var=False).pvalue)
            long_rows.append({"configuration": label, "dataset": ds, "setting": setting,
                              "n_seeds": len(v), "dice_mean": round(v.mean(), 4),
                              "dice_std": round(v.std(ddof=1), 4) if len(v) > 1 else None,
                              "delta_vs_full": round(delta, 4), "welch_p": round(p, 4) if p == p else None})
            if setting == "no TTA":   # the paper table uses the like-for-like no-TTA numbers
                cell = f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else f"{v.mean():.3f}"
                if tag != "improved":
                    cell += f" ({delta:+.3f})"
                row[ds] = cell
    table_rows.append(row)

ablation_long_df = pd.DataFrame(long_rows)
ablation_table_df = pd.DataFrame(table_rows)
pd.set_option("display.width", 250)
print("\nAblation (mean Dice ± std over seeds, no TTA; change vs full model in brackets):\n")
print(ablation_table_df.to_string(index=False))
print("\nDetail (both settings, with Welch p vs full):\n")
print(ablation_long_df.to_string(index=False))

stage_push(ablation_table_df, "ablation_table.csv", kaggle_title="",
           message="ablation table", tagged=False)
stage_push(ablation_long_df, "ablation_detail.csv", kaggle_title="",
           message="ablation detail", tagged=False)
