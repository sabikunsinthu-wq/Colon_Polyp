#!/usr/bin/env python
"""Grad-CAM faithfulness audit (deletion / insertion vs random order) for all three seeds, then combine them.
Needs trained checkpoints (local in <work>/checkpoints, or on Hugging Face via --hf-repo)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamsfnet.cli import parse

_a = parse(__doc__)
from bamsfnet.common import *

# ============================================================
# 14a. EXPLAINABILITY SETUP (multi-seed): settings + checkpoint loader
# ============================================================
# Which trained models to explain. (tag, edge head?, CSAF?) -- the tag is the checkpoint
# name bamsfnet_<tag>_seed<k>.pth. Comparing the full model with the no-edge ablation
# shows whether the boundary head changes WHERE the model looks.
class XCFG:
    MODELS = [
        ("improved",    True,  True),    # full BAMSF-Net
        ("abl_no_edge", False, True),    # ablation: no boundary head (checkpoints already on HF)
    ]
    SEEDS           = (0, 1, 2)         # explain every trained seed, then combine them
    SKIP_DONE_SEEDS = True              # seed 0 is already in your Kaggle dataset -> reused, not recomputed
    MAKE_FIGURES    = False             # figures already exist from the seed-0 run; numbers are what we need
    TARGET_LAYER    = "dec1.out_conv"   # layer Grad-CAM looks at (finest decoder stage, 1/4 resolution)
    N_METRIC_IMGS   = 60                # images per dataset for the faithfulness tests (same images every seed)
    N_FIG_ROWS      = 6                 # rows in each qualitative figure: 2 best, 2 median, 2 worst by Dice
    POINT_TOL_PX    = 7                 # pointing-game tolerance (pixels at 352x352)
    BAND_PX         = 8                 # width of the boundary band for boundary enrichment
    FRACTIONS       = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)  # share of pixels hidden / revealed
    SUBSET_SEED     = 0                 # fixes WHICH images are tested; must stay 0 to match seed-0 results

XDATASETS = [("Kvasir-SEG", val_ds), ("CVC-ColonDB", colondb_ds), ("ETIS-LaribPolypDB", etis_ds)]
XPUSH_DIR = os.path.join(CFG.RESULTS_DIR, "kaggle_push")
os.makedirs(XPUSH_DIR, exist_ok=True)

def get_checkpoint(tag, seed):
    # Look for the file locally first (same session), otherwise download it from Hugging Face.
    name = f"bamsfnet_{tag}_seed{seed}.pth"
    local = os.path.join(CFG.CKPT_DIR, name)
    if os.path.exists(local):
        return local
    assert CFG.HF_REPO_ID, (
        f"{name} is not in {CFG.CKPT_DIR} and no HF_TOKEN/HF_REPO_ID is set to download it.")
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=CFG.HF_REPO_ID, filename=name, token=HF_TOKEN,
                           local_dir=CFG.CKPT_DIR)

def load_trained(tag, use_edge, use_csaf, seed):
    m = BAMSFNet(pretrained=False, use_edge=use_edge, use_csaf=use_csaf).to(DEVICE)
    m.load_state_dict(torch.load(get_checkpoint(tag, seed), map_location=DEVICE))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(True)       # Grad-CAM needs gradients to flow through the network
    return m

# The model built in the model cell (random weights) is not needed: free its memory.
try:
    del model
except NameError:
    pass
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Pull everything already in your Kaggle dataset (incl. the seed-0 Grad-CAM results), so
# finished seeds can be skipped and the next pushed version keeps all earlier files.
if not _PUSH_DIR_SYNCED:
    _sync_previous_runs(XPUSH_DIR)
    _PUSH_DIR_SYNCED = True

def seed_done(seed):
    return all(os.path.exists(os.path.join(XPUSH_DIR, f"explain_metrics_{t}_seed{seed}.csv"))
               for t, _, _ in XCFG.MODELS)

for _s in XCFG.SEEDS:
    print(f"seed {_s}: " + ("already done -> will be reused" if XCFG.SKIP_DONE_SEEDS and seed_done(_s)
                             else "will be computed"))
# ============================================================
# 14b. GRAD-CAM + QUANTITATIVE FAITHFULNESS TESTS, ONE SEED AT A TIME
# ============================================================
# Grad-CAM for segmentation: the "score" is the mean mask logit over the pixels the model
# labelled as polyp. The gradient of that score w.r.t. the feature maps of one layer says
# which channels mattered; weighting the channels by it gives a heatmap of the evidence.
# Nothing here uses the ground truth when building the heatmap -- the ground truth is only
# used afterwards to measure how good the heatmap is.
import matplotlib.pyplot as plt
try:
    from scipy import stats as _xst
except Exception:
    _xst = None

_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
_STD  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

def to_rgb(x):
    # normalised tensor (1,3,H,W) -> float image HxWx3 in [0,1]
    return (x * _STD + _MEAN).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()

class GradCAM:
    def __init__(self, model, layer_name):
        self.model = model
        self.acts = None
        self.hook = model.get_submodule(layer_name).register_forward_hook(self._save)

    def _save(self, module, inputs, output):
        self.acts = output

    def close(self):
        self.hook.remove()

    def __call__(self, x):
        # x: (1,3,H,W) normalised image. Returns heatmap (1,1,H,W) in [0,1], mask probability,
        # the region that was explained, and where that region came from.
        self.model.zero_grad(set_to_none=True)
        with torch.enable_grad():
            logits = self.model(x)["mask"]
            prob = torch.sigmoid(logits)
            region = (prob > 0.5).float()
            source = "pred"
            if region.sum() < 1:
                # The model found nothing. Explain its 1% most polyp-like pixels instead,
                # so we never leak the ground truth into the explanation.
                k = max(1, prob.numel() // 100)
                region = (prob >= prob.flatten().topk(k).values.min()).float()
                source = "top1pct"
            score = (logits * region).sum() / region.sum()
            grads = torch.autograd.grad(score, self.acts)[0]
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam - cam.min()
        cam = cam / cam.max() if cam.max() > 0 else cam
        return cam.detach(), prob.detach(), region.detach(), source

def _band(gt, b):
    # ring of width ~b pixels around the ground-truth boundary (dilation minus erosion)
    k = 2 * b + 1
    return (F.max_pool2d(gt, k, 1, b) + F.max_pool2d(-gt, k, 1, b)).clamp(0, 1)

def _blur(x, k=31):
    p = k // 2
    return F.avg_pool2d(F.pad(x, (p, p, p, p), mode="reflect"), k, 1)

def _auc(y, xs):
    y = np.asarray(y, dtype=np.float64)
    xs = np.asarray(xs, dtype=np.float64)
    return float(np.sum((y[1:] + y[:-1]) / 2.0 * np.diff(xs)) / (xs[-1] - xs[0]))

@torch.no_grad()
def faithfulness(model, x, cam, region, s0, gen):
    # Deletion: hide the top-k% most important pixels (set to the dataset-mean colour) and see
    # how fast the model's confidence in the polyp region falls. Faithful heatmap -> falls fast
    # -> LOW deletion AUC. Insertion: start from a blurred image and reveal the top-k% pixels;
    # faithful heatmap -> confidence recovers fast -> HIGH insertion AUC. Each is compared with
    # the same test using RANDOM pixel order, which controls for artefacts of hiding pixels.
    n = cam.numel()
    ks = torch.round(torch.tensor(XCFG.FRACTIONS, device=DEVICE) * n).long()
    blurred = _blur(x)
    out = {}
    cam_score = cam.flatten() + 1e-8 * torch.rand(n, generator=gen).to(DEVICE)   # random tie-breaking
    rand_score = torch.rand(n, generator=gen).to(DEVICE)
    for name, sc in (("cam", cam_score), ("rand", rand_score)):
        order = torch.argsort(sc, descending=True)
        rank = torch.empty(n, dtype=torch.long, device=DEVICE)
        rank[order] = torch.arange(n, device=DEVICE)
        masks = (rank[None, :] < ks[:, None]).float().view(len(ks), 1, *x.shape[-2:])
        p_del = torch.sigmoid(model(x * (1 - masks))["mask"])
        p_ins = torch.sigmoid(model(x * masks + blurred * (1 - masks))["mask"])
        s_del = ((p_del * region).sum(dim=(1, 2, 3)) / region.sum()) / s0
        s_ins = ((p_ins * region).sum(dim=(1, 2, 3)) / region.sum()) / s0
        out[f"del_auc_{name}"] = _auc(s_del.cpu().numpy(), XCFG.FRACTIONS)
        out[f"ins_auc_{name}"] = _auc(s_ins.cpu().numpy(), XCFG.FRACTIONS)
    return out

def explain_one(model, cam_tool, x, gt, gen, with_faith=True):
    cam, prob, region, source = cam_tool(x)
    pred = (prob > 0.5).float()
    eps = 1e-6
    inter = (pred * gt).sum()
    rec = {
        "region_source": source,
        "dice": float((2 * inter + eps) / (pred.sum() + gt.sum() + eps)),
        "pred_area_pct": float(pred.mean() * 100),
        "gt_area_pct": float(gt.mean() * 100),
        "mean_conf": float((prob * region).sum() / region.sum()),
    }
    tot = float(cam.sum())
    if tot > 0 and gt.sum() > 0:
        e_gt = float((cam * gt).sum()) / tot
        rec["energy_in_gt"] = e_gt
        rec["energy_ratio"] = e_gt / float(gt.mean())          # 1.0 = no better than a uniform heatmap
        band = _band(gt, XCFG.BAND_PX)
        rec["boundary_enrichment"] = (float((cam * band).sum()) / tot) / float(band.mean())
        tol = F.max_pool2d(gt, 2 * XCFG.POINT_TOL_PX + 1, 1, XCFG.POINT_TOL_PX)
        rec["pointing_hit"] = float(tol.flatten()[cam.flatten().argmax()] > 0)
        rec["attention_in_pred"] = float((cam * pred).sum()) / tot
    else:
        for k in ("energy_in_gt", "energy_ratio", "boundary_enrichment", "pointing_hit", "attention_in_pred"):
            rec[k] = float("nan")
    if with_faith:
        s0 = float((prob * region).sum() / region.sum())
        rec.update(faithfulness(model, x, cam, region, max(s0, 1e-6), gen))
    return rec, cam, prob

def fixed_subset(ds, n):
    # same images for every model -> paired comparisons; seeded, so reproducible
    return sorted(random.Random(XCFG.SUBSET_SEED).sample(range(len(ds)), min(n, len(ds))))

def make_figure(tag, ds_name, ds, recs, cam_tool, model):
    order = sorted(range(len(recs)), key=lambda i: -recs[i]["dice"])
    n = len(order)
    pos = [0, 1, n // 2 - 1, n // 2, n - 2, n - 1][:XCFG.N_FIG_ROWS]
    pos = [p for i, p in enumerate(pos) if 0 <= p < n and p not in pos[:i]]
    fig, axes = plt.subplots(len(pos), 4, figsize=(11, 2.7 * len(pos)))
    axes = np.atleast_2d(axes)
    for r, p in enumerate(pos):
        rec = recs[order[p]]
        img, gt = ds[rec["idx"]]
        x = img.unsqueeze(0).to(DEVICE)
        cam, prob, _, _ = cam_tool(x)
        rgb = to_rgb(x)
        pred = (prob[0, 0] > 0.5).cpu().numpy()
        g = gt[0].numpy()
        axes[r, 0].imshow(rgb)
        axes[r, 1].imshow(g, cmap="gray", vmin=0, vmax=1)
        axes[r, 2].imshow(pred, cmap="gray", vmin=0, vmax=1)
        axes[r, 3].imshow(rgb)
        axes[r, 3].imshow(cam[0, 0].cpu().numpy(), cmap="jet", alpha=0.5, vmin=0, vmax=1)
        if g.max() > 0:
            axes[r, 3].contour(g, levels=[0.5], colors="white", linewidths=1.2)
        label = "best" if p < 2 else ("worst" if p >= n - 2 else "median")
        axes[r, 0].set_ylabel(f"{label}\nDice {rec['dice']:.2f}", fontsize=9)
        if r == 0:
            for c, t in enumerate(["Image", "Ground truth", "Prediction", "Grad-CAM (white = true polyp)"]):
                axes[r, c].set_title(t, fontsize=10)
        for c in range(4):
            axes[r, c].set_xticks([]); axes[r, c].set_yticks([])
    fig.suptitle(f"{tag} - {ds_name}: 2 best, 2 median, 2 worst images by Dice (not hand-picked)", fontsize=11)
    fig.tight_layout()
    path = os.path.join(XPUSH_DIR, f"gradcam_{tag}_{ds_name}.jpg")   # JPEG keeps the Kaggle dataset small
    fig.savefig(path, dpi=130, pil_kwargs={"quality": 90})
    plt.show()
    plt.close(fig)
    return path

def _ms(s):
    s = s.dropna()
    return f"{s.mean():.3f} ± {s.std():.3f}" if len(s) > 1 else (f"{s.mean():.3f}" if len(s) else "n/a")

def _wilcoxon(a, b, alt):
    try:
        return float(_xst.wilcoxon(a, b, alternative=alt).pvalue)
    except Exception:
        return float("nan")

def xpush(message):
    ok = push_dir_as_kaggle_dataset(XPUSH_DIR, CFG.KAGGLE_DATASET_SLUG, CFG.KAGGLE_DATASET_TITLE, message)
    print("Pushed to Kaggle." if ok else "Results saved locally in " + XPUSH_DIR)

def run_seed(seed):
    # Same code and same images as the seed-0 run; only the checkpoints change.
    models = {}
    for tag, ue, uc in XCFG.MODELS:
        models[tag] = load_trained(tag, ue, uc, seed)
        d, _ = evaluate(models[tag], val_loader, use_tta=False)
        print(f"loaded {tag} seed {seed}: Kvasir-SEG Dice (no TTA) = {d:.4f}")
        if d < 0.5 and not CFG.SMOKE_TEST:
            print("  WARNING: Dice is far below ~0.92 -> these may not be the trained weights.")

    records = []
    for tag, model in models.items():
        cam_tool = GradCAM(model, XCFG.TARGET_LAYER)
        for ds_name, ds in XDATASETS:
            recs = []
            for i in tqdm(fixed_subset(ds, XCFG.N_METRIC_IMGS), desc=f"seed {seed} / {tag} / {ds_name}"):
                img, gt = ds[i]
                gen = torch.Generator().manual_seed(1000 + i)
                rec, _, _ = explain_one(model, cam_tool, img.unsqueeze(0).to(DEVICE),
                                        gt.unsqueeze(0).to(DEVICE), gen)
                rec.update({"model": tag, "seed": seed, "dataset": ds_name, "idx": i})
                recs.append(rec)
            if XCFG.MAKE_FIGURES:
                make_figure(f"{tag}_seed{seed}", ds_name, ds, recs, cam_tool, model)
            records += recs
        cam_tool.close()

    df = pd.DataFrame(records)
    for tag in models:
        df[df["model"] == tag].to_csv(
            os.path.join(XPUSH_DIR, f"explain_metrics_{tag}_seed{seed}.csv"), index=False)

    # per-seed summary (same table and file layout as the seed-0 run)
    rows = []
    for (tag, ds_name), g in df.groupby(["model", "dataset"], sort=False):
        ok = g.dropna(subset=["del_auc_cam", "del_auc_rand"])
        rows.append({
            "model": tag, "dataset": ds_name, "n_images": len(g),
            "dice": _ms(g["dice"]),
            "energy_in_polyp (higher=better)": _ms(g["energy_in_gt"]),
            "energy_ratio (1=uniform)": _ms(g["energy_ratio"]),
            "pointing_game_hit": f"{g['pointing_hit'].mean():.3f}",
            "boundary_enrichment (1=uniform)": _ms(g["boundary_enrichment"]),
            "deletion_AUC_cam (lower=better)": _ms(g["del_auc_cam"]),
            "deletion_AUC_random": _ms(g["del_auc_rand"]),
            "deletion_p (cam<random)": _wilcoxon(ok["del_auc_cam"], ok["del_auc_rand"], "less"),
            "insertion_AUC_cam (higher=better)": _ms(g["ins_auc_cam"]),
            "insertion_AUC_random": _ms(g["ins_auc_rand"]),
            "insertion_p (cam>random)": _wilcoxon(ok["ins_auc_cam"], ok["ins_auc_rand"], "greater"),
        })
    summary = pd.DataFrame(rows)
    print(f"\nGrad-CAM quality, seed {seed}:\n")
    print(summary.set_index(["model", "dataset"]).T.to_string())
    summary.to_csv(os.path.join(XPUSH_DIR, f"explain_summary_seed{seed}.csv"), index=False)

    tags = list(models)
    if len(tags) >= 2:
        a_tag, b_tag = tags[0], tags[1]
        cmp_rows = []
        for ds_name, _ in XDATASETS:
            a = df[(df.model == a_tag) & (df.dataset == ds_name)].set_index("idx")
            b = df[(df.model == b_tag) & (df.dataset == ds_name)].set_index("idx")
            common = a.index.intersection(b.index)
            for metric in ["energy_ratio", "boundary_enrichment", "del_auc_cam", "dice"]:
                va, vb = a.loc[common, metric], b.loc[common, metric]
                ok = va.notna() & vb.notna()
                cmp_rows.append({
                    "dataset": ds_name, "metric": metric, "n": int(ok.sum()),
                    a_tag: round(float(va[ok].mean()), 4), b_tag: round(float(vb[ok].mean()), 4),
                    "diff": round(float(va[ok].mean() - vb[ok].mean()), 4),
                    "wilcoxon_p_two_sided": _wilcoxon(va[ok], vb[ok], "two-sided"),
                })
        pd.DataFrame(cmp_rows).to_csv(
            os.path.join(XPUSH_DIR, f"explain_model_comparison_seed{seed}.csv"), index=False)

    del models
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

# ---------------- run every seed that is not done yet; push after each one ----------------
for seed in XCFG.SEEDS:
    if XCFG.SKIP_DONE_SEEDS and seed_done(seed):
        print(f"seed {seed}: results already in the Kaggle dataset -> skipped")
        continue
    run_seed(seed)
    xpush(f"explainability: Grad-CAM metrics seed {seed}")
# ============================================================
# 14d. COMBINE THE SEEDS: is Grad-CAM faithful in every trained model, not just seed 0?
# ============================================================
# Two ways of combining, both reported:
#  * per seed  : the test is run separately for each seed; "k/3 seeds" says how many pass (p < 0.05).
#                This is the honest count -- a claim that holds in 3/3 seeds is robust.
#  * pooled    : each image's value is averaged over the seeds first, then ONE paired Wilcoxon test
#                runs over the images (the images are the same in every seed, so they are the units).
#                This describes the "average trained model".
# Seed-to-seed spread is shown as mean ± std of the per-seed means.
ALPHA = 0.05
_frames, _missing = [], []
for _tag, _, _ in XCFG.MODELS:
    for _s in XCFG.SEEDS:
        _p = os.path.join(XPUSH_DIR, f"explain_metrics_{_tag}_seed{_s}.csv")
        if os.path.exists(_p):
            _frames.append(pd.read_csv(_p))
        else:
            _missing.append(f"{_tag} seed {_s}")
assert _frames, "No explain_metrics_*.csv found - run cell 14b first."
if _missing:
    print("MISSING (left out of the tables below):", ", ".join(_missing))
ms_df = pd.concat(_frames, ignore_index=True)
_DS_ORDER = [d for d, _ in XDATASETS]

def _seed_spread(g, col):
    per_seed = g.groupby("seed")[col].mean()
    return (f"{per_seed.mean():.3f} ± {per_seed.std():.3f}" if len(per_seed) > 1
            else f"{per_seed.mean():.3f}")

def _verdict(k, n):
    if n == 0:
        return "no data"
    if k == n:
        return f"YES, in every seed ({k}/{n})"
    if k == 0:
        return f"NO, in no seed (0/{n})"
    return f"MIXED ({k}/{n} seeds)"

per_seed_rows, sum_rows = [], []
for (tag, ds_name), g in ms_df.groupby(["model", "dataset"], sort=False):
    seeds = sorted(g["seed"].unique())
    k_del = k_ins = 0
    for s in seeds:
        gs = g[g.seed == s].dropna(subset=["del_auc_cam", "del_auc_rand"])
        p_del = _wilcoxon(gs["del_auc_cam"], gs["del_auc_rand"], "less")
        p_ins = _wilcoxon(gs["ins_auc_cam"], gs["ins_auc_rand"], "greater")
        k_del += int(p_del < ALPHA)
        k_ins += int(p_ins < ALPHA)
        per_seed_rows.append({
            "model": tag, "dataset": ds_name, "seed": int(s), "n_images": len(gs),
            "dice": round(gs["dice"].mean(), 4),
            "energy_in_polyp": round(gs["energy_in_gt"].mean(), 4),
            "pointing_hit": round(gs["pointing_hit"].mean(), 4),
            "boundary_enrichment": round(gs["boundary_enrichment"].mean(), 4),
            "del_auc_cam": round(gs["del_auc_cam"].mean(), 4),
            "del_auc_rand": round(gs["del_auc_rand"].mean(), 4),
            "deletion_p (cam<random)": p_del,
            "ins_auc_cam": round(gs["ins_auc_cam"].mean(), 4),
            "ins_auc_rand": round(gs["ins_auc_rand"].mean(), 4),
            "insertion_p (cam>random)": p_ins,
        })
    avg = g.groupby("idx")[["del_auc_cam", "del_auc_rand", "ins_auc_cam", "ins_auc_rand"]].mean().dropna()
    sum_rows.append({
        "model": tag, "dataset": ds_name, "seeds": len(seeds), "images_per_seed": g.groupby("seed").size().min(),
        "dice": _seed_spread(g, "dice"),
        "energy_in_polyp": _seed_spread(g, "energy_in_gt"),
        "pointing_game_hit": _seed_spread(g, "pointing_hit"),
        "boundary_enrichment": _seed_spread(g, "boundary_enrichment"),
        "deletion_AUC_cam (lower=better)": _seed_spread(g, "del_auc_cam"),
        "deletion_AUC_random": _seed_spread(g, "del_auc_rand"),
        "deletion: cam beats random?": _verdict(k_del, len(seeds)),
        "deletion_p_pooled": _wilcoxon(avg["del_auc_cam"], avg["del_auc_rand"], "less"),
        "insertion_AUC_cam (higher=better)": _seed_spread(g, "ins_auc_cam"),
        "insertion_AUC_random": _seed_spread(g, "ins_auc_rand"),
        "insertion: cam beats random?": _verdict(k_ins, len(seeds)),
        "insertion_p_pooled": _wilcoxon(avg["ins_auc_cam"], avg["ins_auc_rand"], "greater"),
    })

ms_per_seed = pd.DataFrame(per_seed_rows)
ms_summary = pd.DataFrame(sum_rows)
ms_per_seed.to_csv(os.path.join(XPUSH_DIR, "explain_multiseed_per_seed.csv"), index=False)
ms_summary.to_csv(os.path.join(XPUSH_DIR, "explain_multiseed_summary.csv"), index=False)
print("Grad-CAM faithfulness over seeds (mean ± std of the per-seed means; verdict = per-seed Wilcoxon, p < 0.05):\n")
print(ms_summary.set_index(["model", "dataset"]).T.to_string())

# ---- does the boundary head change where the model looks? (full vs no_edge, same images, every seed) ----
cmp_rows = []
_tags = [t for t, _, _ in XCFG.MODELS]
if len(_tags) >= 2:
    a_tag, b_tag = _tags[0], _tags[1]
    for ds_name in _DS_ORDER:
        for metric in ["del_auc_cam", "energy_ratio", "boundary_enrichment", "dice"]:
            diffs, ps, a_means, b_means = [], [], [], []
            pooled_a, pooled_b = [], []
            for s in XCFG.SEEDS:
                a = ms_df[(ms_df.model == a_tag) & (ms_df.dataset == ds_name) & (ms_df.seed == s)].set_index("idx")
                b = ms_df[(ms_df.model == b_tag) & (ms_df.dataset == ds_name) & (ms_df.seed == s)].set_index("idx")
                common = a.index.intersection(b.index)
                if len(common) == 0:
                    continue
                va, vb = a.loc[common, metric], b.loc[common, metric]
                ok = va.notna() & vb.notna()
                a_means.append(va[ok].mean()); b_means.append(vb[ok].mean())
                diffs.append(va[ok].mean() - vb[ok].mean())
                ps.append(_wilcoxon(va[ok], vb[ok], "two-sided"))
                pooled_a.append(va[ok]); pooled_b.append(vb[ok])
            if not diffs:
                continue
            pa = pd.concat(pooled_a, axis=1).mean(axis=1)
            pb = pd.concat(pooled_b, axis=1).mean(axis=1)
            both = pa.notna() & pb.notna()
            sign = np.sign(np.mean(diffs))
            same_sign_sig = sum(1 for d, p in zip(diffs, ps) if np.sign(d) == sign and p < ALPHA)
            cmp_rows.append({
                "dataset": ds_name, "metric": metric, "seeds": len(diffs),
                f"{a_tag} (mean over seeds)": round(float(np.mean(a_means)), 4),
                f"{b_tag} (mean over seeds)": round(float(np.mean(b_means)), 4),
                "diff mean ± std": (f"{np.mean(diffs):+.4f} ± {np.std(diffs, ddof=1):.4f}" if len(diffs) > 1
                                    else f"{np.mean(diffs):+.4f}"),
                "per-seed diffs": " / ".join(f"{d:+.3f}" for d in diffs),
                "per-seed p": " / ".join(f"{p:.3g}" for p in ps),
                "seeds same direction & p<0.05": f"{same_sign_sig}/{len(diffs)}",
                "p_pooled (two-sided)": _wilcoxon(pa[both], pb[both], "two-sided"),
            })
    ms_compare = pd.DataFrame(cmp_rows)
    ms_compare.to_csv(os.path.join(XPUSH_DIR, "explain_multiseed_comparison.csv"), index=False)
    print(f"\n{a_tag} vs {b_tag} over seeds (diff = {a_tag} - {b_tag}; "
          f"del_auc_cam lower = more faithful):\n")
    print(ms_compare.to_string(index=False))

xpush("explainability: multi-seed Grad-CAM summary")
# ============================================================
# 14e. PRINT THE RESULT CSVs AS PLAIN TEXT (copy everything between the ===== lines)
# ============================================================
# Works on its own too: if the session restarted and the files are gone, run ONLY this cell
# (Secrets attached, Internet on) and it downloads them from your Kaggle dataset first.
import os, glob, subprocess

_DIR = "/kaggle/working/results/kaggle_push"
try:
    _DIR = XPUSH_DIR                      # use the run's folder when the run is in memory
except NameError:
    pass

_WANT = [
    "explain_multiseed_summary.csv",       # main result: faithfulness over 3 seeds
    "explain_multiseed_comparison.csv",    # full model vs no-edge model over 3 seeds
    "explain_multiseed_per_seed.csv",      # every seed's numbers side by side
    "explain_summary_seed0.csv", "explain_summary_seed1.csv", "explain_summary_seed2.csv",
    "explain_model_comparison_seed0.csv", "explain_model_comparison_seed1.csv",
    "explain_model_comparison_seed2.csv",
]

if not all(os.path.exists(os.path.join(_DIR, f)) for f in _WANT[:3]):
    print("Some files are not here (new session?) -> downloading them from your Kaggle dataset ...")
    try:
        from kaggle_secrets import UserSecretsClient
        _sc = UserSecretsClient()
        for _k in ("KAGGLE_USERNAME", "KAGGLE_KEY"):
            os.environ.setdefault(_k, _sc.get_secret(_k))
    except Exception:
        pass
    os.makedirs(_DIR, exist_ok=True)
    subprocess.run(["pip", "install", "-q", "kaggle"])
    _r = subprocess.run(["kaggle", "datasets", "download", "-d",
                         f"{os.environ.get('KAGGLE_USERNAME')}/polyp-seg-bamsfnet-results",
                         "-p", _DIR, "--unzip", "-q"], capture_output=True, text=True)
    print("download ok" if _r.returncode == 0 else "download FAILED:\n" + _r.stdout + _r.stderr)

for _f in _WANT:
    _p = os.path.join(_DIR, _f)
    print(f"\n===== BEGIN {_f} =====")
    if os.path.exists(_p):
        with open(_p) as fh:
            print(fh.read().rstrip())
    else:
        print("(file not found - this part of the run did not finish)")
    print(f"===== END {_f} =====")
print("\nDone. Copy the whole output of this cell and paste it to Claude.")
