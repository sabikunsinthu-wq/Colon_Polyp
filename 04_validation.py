#!/usr/bin/env python
"""Extra segmentation metrics (S/E/wF/MAE), Grad-CAM model-randomization check, robust deletion/insertion summaries.
Needs trained checkpoints (3 seeds, full model and no-boundary-head model)."""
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
    print("Pushed to Kaggle." if ok else "Kaggle push FAILED - files are saved locally in " + XPUSH_DIR)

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
# ============================================================
# V1. EXTRA SEGMENTATION METRICS from the saved checkpoints (no training)
#     S-measure, E-measure, weighted F-measure and MAE, plus Dice / IoU as a check
# ============================================================
import sys, subprocess
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "pysodmetrics"], capture_output=True)
import py_sod_metrics as SOD
try:
    from scipy import stats as _vst
except Exception:
    _vst = None

class VCFG:
    MODELS = XCFG.MODELS          # (tag, edge head?, CSAF?): the full model and the no-boundary-head ablation
    SEEDS  = (0, 1, 2)
    SETS   = [("Kvasir-SEG", val_loader, val_ds), ("CVC-ColonDB", colondb_loader, colondb_ds),
              ("ETIS-LaribPolypDB", etis_loader, etis_ds)]

@torch.no_grad()
def extra_metrics(model, loader):
    # Probability maps (no TTA, 352x352) are scaled to 0-255 as in the usual SOD / polyp evaluation code.
    model.eval()
    sm, em, wf, mae = SOD.Smeasure(), SOD.Emeasure(), SOD.WeightedFmeasure(), SOD.MAE()
    dices, ious = [], []
    for imgs, masks in loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        prob = torch.sigmoid(model(imgs)["mask"])
        d, i = dice_iou(prob, masks, from_logits=False)
        dices.append(d.cpu()); ious.append(i.cpu())
        p8 = (prob[:, 0].cpu().numpy() * 255).round().astype(np.uint8)
        g8 = ((masks[:, 0].cpu().numpy() > 0.5) * 255).astype(np.uint8)
        for k in range(len(p8)):
            for m in (sm, em, wf, mae):
                m.step(pred=p8[k], gt=g8[k])
    e = em.get_results()["em"]
    return {"dice_no_tta": float(torch.cat(dices).mean()), "iou_no_tta": float(torch.cat(ious).mean()),
            "S_measure": float(sm.get_results()["sm"]),
            "mean_E_measure": float(np.mean(e["curve"])), "adaptive_E_measure": float(e["adp"]),
            "weighted_F": float(wf.get_results()["wfm"]), "MAE": float(mae.get_results()["mae"])}

v1_rows = []
for tag, ue, uc in VCFG.MODELS:
    for seed in VCFG.SEEDS:
        csv_path = os.path.join(XPUSH_DIR, f"extra_metrics_{tag}_seed{seed}.csv")
        if os.path.exists(csv_path):
            v1_rows += pd.read_csv(csv_path).to_dict("records")
            print(f"{tag} seed {seed}: already computed -> reused")
            continue
        m = load_trained(tag, ue, uc, seed)
        part = []
        for name, loader, ds in VCFG.SETS:
            r = extra_metrics(m, loader)
            r.update({"model": tag, "seed": seed, "dataset": name, "n_images": len(ds)})
            part.append(r)
        pd.DataFrame(part).to_csv(csv_path, index=False)
        v1_rows += part
        print(f"{tag} seed {seed}: done")
        del m
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

v1_df = pd.DataFrame(v1_rows)
# consistency check against the Dice already reported (same checkpoints, same split -> must match)
for seed in VCFG.SEEDS:
    f = os.path.join(XPUSH_DIR, f"final_results_improved_seed{seed}.csv")
    if os.path.exists(f):
        ref = pd.read_csv(f).set_index("dataset")["dice_no_tta"]
        now = v1_df[(v1_df.model == "improved") & (v1_df.seed == seed)].set_index("dataset")["dice_no_tta"]
        print(f"seed {seed}: max |Dice difference| vs reported results =", float((ref.reindex(now.index) - now).abs().max()))

metrics_cols = ["dice_no_tta", "iou_no_tta", "S_measure", "mean_E_measure", "adaptive_E_measure", "weighted_F", "MAE"]
rows = []
for (tag, ds), g in v1_df.groupby(["model", "dataset"], sort=False):
    row = {"model": tag, "dataset": ds, "n_seeds": g["seed"].nunique()}
    for c in metrics_cols:
        row[c] = f"{g[c].mean():.3f} ± {g[c].std(ddof=1):.3f}" if len(g) > 1 else f"{g[c].mean():.3f}"
    rows.append(row)
v1_summary = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print("\nExtra metrics, mean ± std over seeds (no TTA):\n")
print(v1_summary.to_string(index=False))
v1_df.to_csv(os.path.join(XPUSH_DIR, "extra_metrics_all.csv"), index=False)
v1_summary.to_csv(os.path.join(XPUSH_DIR, "extra_metrics_summary.csv"), index=False)
xpush("validation: extra segmentation metrics (S, E, weighted F, MAE)")
# ============================================================
# V2. SANITY CHECK FOR GRAD-CAM: MODEL RANDOMIZATION (Adebayo et al., NeurIPS 2018)
# ============================================================
# If a heatmap really depends on what the model learned, it must change when the learned weights are
# destroyed. We re-initialize the trained model cumulatively from the output side to the input side
# and compare each heatmap with the heatmap of the trained model on the same image. A heatmap that
# stays similar after the weights are random is explaining the input or the architecture, not the model.
import copy
from scipy import stats as _rst

class RCFG:
    SEEDS    = (0, 1, 2)
    N_IMGS   = 30                    # first 30 of the 60 fixed images per dataset (same images as the faithfulness tests)
    STAGES   = [("output heads",          ["mask_head", "edge_head", "edge_gate"]),
                ("+ decoder stage 1",     ["dec1"]),
                ("+ decoder stage 2",     ["dec2"]),
                ("+ decoder stage 3, proj", ["dec3", "proj4"]),
                ("+ encoder (all layers)", ["encoder"])]
    DOWN     = 4                     # compare heatmaps at 1/4 of the input resolution (fast, noise-robust)

def randomize_(model, names, seed):
    torch.manual_seed(seed)
    for n in names:
        sub = getattr(model, n, None)
        if sub is None:
            continue
        for mod in sub.modules():
            if hasattr(mod, "reset_parameters"):
                mod.reset_parameters()

def _small(cam):
    return F.avg_pool2d(cam, RCFG.DOWN)[0, 0].flatten().cpu().numpy()

def _corr(a, b):
    if a.std() < 1e-12 or b.std() < 1e-12:
        return float("nan"), float("nan")
    return float(_rst.spearmanr(a, b).correlation), float(np.corrcoef(a, b)[0, 1])

v2_rows = []
for seed in RCFG.SEEDS:
    csv_path = os.path.join(XPUSH_DIR, f"randomization_seed{seed}.csv")
    if os.path.exists(csv_path):
        v2_rows += pd.read_csv(csv_path).to_dict("records")
        print(f"seed {seed}: already computed -> reused")
        continue
    trained = load_trained("improved", True, True, seed)
    part = []
    for ds_name, ds in XDATASETS:
        idxs = fixed_subset(ds, XCFG.N_METRIC_IMGS)[:RCFG.N_IMGS]
        ref_cams = {}
        tool = GradCAM(trained, XCFG.TARGET_LAYER)
        for i in idxs:
            img, gt = ds[i]
            cam, prob, _, _ = tool(img.unsqueeze(0).to(DEVICE))
            ref_cams[i] = _small(cam)
        tool.close()
        rand_model = copy.deepcopy(trained)
        for s_idx, (label, names) in enumerate(RCFG.STAGES):
            randomize_(rand_model, names, seed=1234 + s_idx)          # cumulative: earlier stages stay random
            tool = GradCAM(rand_model, XCFG.TARGET_LAYER)
            for i in idxs:
                img, gt = ds[i]
                x = img.unsqueeze(0).to(DEVICE)
                cam, prob, _, _ = tool(x)
                rho, r = _corr(ref_cams[i], _small(cam))
                pred = (prob > 0.5).float()
                g = gt.unsqueeze(0).to(DEVICE)
                dice = float((2 * (pred * g).sum() + 1e-6) / (pred.sum() + g.sum() + 1e-6))
                part.append({"seed": seed, "dataset": ds_name, "idx": i, "stage": s_idx + 1, "randomized": label,
                             "spearman": rho, "pearson": r, "dice_of_randomized_model": dice})
            tool.close()
        del rand_model
    pd.DataFrame(part).to_csv(csv_path, index=False)
    v2_rows += part
    print(f"seed {seed}: done")
    del trained
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

v2_df = pd.DataFrame(v2_rows)
v2_df.to_csv(os.path.join(XPUSH_DIR, "randomization_all.csv"), index=False)
agg = (v2_df.groupby(["dataset", "stage", "randomized"], sort=True)
       .agg(n=("spearman", "size"), nan_maps=("spearman", lambda s: int(s.isna().sum())),
            spearman_mean=("spearman", "mean"), spearman_median=("spearman", "median"),
            dice_of_randomized=("dice_of_randomized_model", "mean")).reset_index())
agg[["spearman_mean", "spearman_median", "dice_of_randomized"]] = agg[["spearman_mean", "spearman_median", "dice_of_randomized"]].round(3)
print("\nSimilarity (Spearman rank correlation) between the heatmap of the trained model and of the randomized model.")
print("A faithful explanation should fall toward 0 as more layers are randomized.\n")
print(agg.to_string(index=False))
# per-seed means, so the spread over trained models is visible
per_seed = (v2_df.groupby(["dataset", "stage", "seed"])["spearman"].mean().unstack("seed").round(3))
print("\nMean Spearman per seed:\n"); print(per_seed.to_string())
agg.to_csv(os.path.join(XPUSH_DIR, "randomization_summary.csv"), index=False)
xpush("validation: Grad-CAM model-randomization sanity check")
# ============================================================
# V3. ROBUST DELETION / INSERTION SUMMARY (medians, and without near-zero-confidence images)
# ============================================================
# The mean AUC on ETIS is inflated by a few images where the model's initial confidence s(0) is almost zero, because the
# curve is divided by s(0). Medians are not affected by those images. We also repeat the cam-vs-random test after
# excluding images with s(0) < 0.10 and say how many images that removes.
# Needs the per-image files explain_metrics_<model>_seed<k>.csv from the earlier Grad-CAM run (pulled from your Kaggle dataset).
S0_MIN = 0.10
v3_files = sorted(glob.glob(os.path.join(XPUSH_DIR, "explain_metrics_improved_seed*.csv")))
if not v3_files:
    print("No explain_metrics_improved_seed*.csv found in the Kaggle dataset -> run the multi-seed Grad-CAM notebook first.")
    v3_summary = pd.DataFrame()
else:
    e = pd.concat([pd.read_csv(f) for f in v3_files], ignore_index=True)
    e["s0"] = e["mean_conf"]
    rows = []
    for (ds, seed), g in e.groupby(["dataset", "seed"], sort=True):
        k = g[g.s0 >= S0_MIN]
        row = {"dataset": ds, "seed": int(seed), "n": len(g), "n_excluded_s0<%.2f" % S0_MIN: int(len(g) - len(k))}
        for name, d in (("all", g), ("kept", k)):
            for m in ("del_auc_cam", "del_auc_rand", "ins_auc_cam", "ins_auc_rand"):
                row[f"{m}_median_{name}"] = round(float(d[m].median()), 3)
            row[f"del_p_{name}"] = float(_wilcoxon(d["del_auc_cam"], d["del_auc_rand"], "less")) if len(d) > 5 else float("nan")
            row[f"ins_p_{name}"] = float(_wilcoxon(d["ins_auc_cam"], d["ins_auc_rand"], "greater")) if len(d) > 5 else float("nan")
        rows.append(row)
    v3_summary = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print(v3_summary.to_string(index=False))
    v3_summary.to_csv(os.path.join(XPUSH_DIR, "explain_robust_summary.csv"), index=False)
    xpush("validation: robust deletion/insertion summary (medians, s0 filter)")
# ============================================================
# V4. PRINT THE RESULT CSVs AS PLAIN TEXT (copy everything between the ===== lines)
# ============================================================
for name in ["extra_metrics_summary.csv", "randomization_summary.csv", "explain_robust_summary.csv"]:
    p = os.path.join(XPUSH_DIR, name)
    print(f"\n===== {name} =====")
    print(open(p).read() if os.path.exists(p) else "(not produced)")
    print(f"===== end {name} =====")
p = os.path.join(XPUSH_DIR, "randomization_all.csv")
if os.path.exists(p):
    r = pd.read_csv(p)
    print("\n===== randomization per seed (mean Spearman) =====")
    print(r.groupby(["dataset", "stage", "seed"])["spearman"].mean().unstack("seed").round(3).to_string())
    print("===== end =====")
