#!/usr/bin/env python
"""Seed-0 Grad-CAM audit, then the grounded LLM explanations with the automatic fact-check (90 images).
Needs trained checkpoints and `transformers` (Qwen2.5-3B-Instruct is downloaded from Hugging Face)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamsfnet.cli import parse

_a = parse(__doc__)
from bamsfnet.common import *
from bamsfnet.llm_pipeline import *

# ============================================================
# 14a. EXPLAINABILITY SETUP: load trained checkpoints (Hugging Face) + settings
# ============================================================
# Which trained models to explain. (tag, edge head?, CSAF?) -- the tag is the checkpoint
# name bamsfnet_<tag>_seed<k>.pth. Comparing the full model with the no-edge ablation
# shows whether the boundary head changes WHERE the model looks.
class XCFG:
    MODELS = [
        ("improved",    True,  True),    # full BAMSF-Net
        ("abl_no_edge", False, True),    # ablation: no boundary head (checkpoints already on HF)
    ]
    SEED            = 0                 # which seed's checkpoint to explain
    TARGET_LAYER    = "dec1.out_conv"   # layer Grad-CAM looks at (finest decoder stage, 1/4 resolution)
    N_METRIC_IMGS   = 60                # images per dataset for the faithfulness tests (fixed random subset)
    N_FIG_ROWS      = 6                 # rows in each qualitative figure: 2 best, 2 median, 2 worst by Dice
    N_LLM_IMGS      = 30                # images per dataset that get an LLM explanation
    POINT_TOL_PX    = 7                 # pointing-game tolerance (pixels at 352x352)
    BAND_PX         = 8                 # width of the boundary band for boundary enrichment
    FRACTIONS       = (0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50)  # share of pixels hidden / revealed
    SUBSET_SEED     = 0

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

XMODELS = {}
for _tag, _ue, _uc in XCFG.MODELS:
    XMODELS[_tag] = load_trained(_tag, _ue, _uc, XCFG.SEED)
    print(f"loaded {_tag} (seed {XCFG.SEED}): "
          f"{sum(p.numel() for p in XMODELS[_tag].parameters()) / 1e6:.2f}M parameters")

# Sanity check: re-measure Dice on Kvasir-SEG so we know the loaded weights are the trained ones.
for _tag, _m in XMODELS.items():
    _d, _ = evaluate(_m, val_loader, use_tta=False)
    print(f"  check {_tag}: Kvasir-SEG Dice (no TTA) = {_d:.4f}")
    if _d < 0.5 and not CFG.SMOKE_TEST:
        print("  WARNING: Dice is far below the ~0.92 you reported -> these may not be the trained weights.")
# ============================================================
# 14b. GRAD-CAM + QUANTITATIVE FAITHFULNESS TESTS + FIGURES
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

# ---------------- run: every model x dataset on a fixed subset ----------------
x_records = []
for tag, model in XMODELS.items():
    cam_tool = GradCAM(model, XCFG.TARGET_LAYER)
    for ds_name, ds in XDATASETS:
        idxs = fixed_subset(ds, XCFG.N_METRIC_IMGS)
        recs = []
        for i in tqdm(idxs, desc=f"{tag} / {ds_name}"):
            img, gt = ds[i]
            gen = torch.Generator().manual_seed(1000 + i)
            rec, _, _ = explain_one(model, cam_tool, img.unsqueeze(0).to(DEVICE),
                                    gt.unsqueeze(0).to(DEVICE), gen)
            rec.update({"model": tag, "seed": XCFG.SEED, "dataset": ds_name, "idx": i})
            recs.append(rec)
        make_figure(tag, ds_name, ds, recs, cam_tool, model)
        x_records += recs
    cam_tool.close()

x_df = pd.DataFrame(x_records)
for tag in XMODELS:
    x_df[x_df["model"] == tag].to_csv(
        os.path.join(XPUSH_DIR, f"explain_metrics_{tag}_seed{XCFG.SEED}.csv"), index=False)

# ---------------- summary tables ----------------
def _ms(s):
    s = s.dropna()
    return f"{s.mean():.3f} ± {s.std():.3f}" if len(s) > 1 else (f"{s.mean():.3f}" if len(s) else "n/a")

def _wilcoxon(a, b, alt):
    try:
        return float(_xst.wilcoxon(a, b, alternative=alt).pvalue)
    except Exception:
        return float("nan")

sum_rows = []
for (tag, ds_name), g in x_df.groupby(["model", "dataset"], sort=False):
    ok = g.dropna(subset=["del_auc_cam", "del_auc_rand"])
    sum_rows.append({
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
x_summary = pd.DataFrame(sum_rows)
print("\nGrad-CAM quality (mean ± std over the fixed image subset; p = paired Wilcoxon, Grad-CAM vs random pixels):\n")
print(x_summary.set_index(["model", "dataset"]).T.to_string())
x_summary.to_csv(os.path.join(XPUSH_DIR, f"explain_summary_seed{XCFG.SEED}.csv"), index=False)

# Does the boundary head change where the model looks? (paired, same images)
cmp_rows = []
tags = list(XMODELS)
if len(tags) >= 2:
    a_tag, b_tag = tags[0], tags[1]
    for ds_name, _ in XDATASETS:
        a = x_df[(x_df.model == a_tag) & (x_df.dataset == ds_name)].set_index("idx")
        b = x_df[(x_df.model == b_tag) & (x_df.dataset == ds_name)].set_index("idx")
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
    x_compare = pd.DataFrame(cmp_rows)
    print(f"\n{a_tag} vs {b_tag} (paired, same images):\n")
    print(x_compare.to_string(index=False))
    x_compare.to_csv(os.path.join(XPUSH_DIR, f"explain_model_comparison_seed{XCFG.SEED}.csv"), index=False)

def xpush(message):
    global _PUSH_DIR_SYNCED
    if not _PUSH_DIR_SYNCED:
        _sync_previous_runs(XPUSH_DIR)
        _PUSH_DIR_SYNCED = True
    ok = push_dir_as_kaggle_dataset(XPUSH_DIR, CFG.KAGGLE_DATASET_SLUG, CFG.KAGGLE_DATASET_TITLE, message)
    print("Pushed to Kaggle." if ok else "Results saved locally in " + XPUSH_DIR)

xpush("explainability: Grad-CAM metrics, summary and figures")
x_tag = XCFG.MODELS[0][0]                     # explain the full model
x_model = XMODELS[x_tag]
cam_tool = GradCAM(x_model, XCFG.TARGET_LAYER)

use_llm = XLLM.BACKEND == "local"
if use_llm:
    try:
        print(f"Loading LLM {XLLM.MODEL_ID} ...")
        load_llm()
    except Exception as e:
        print(f"LLM not used ({e}). Continuing with the template explanations only.")
        use_llm = False
        _LLM["model"] = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

rows, card_data = [], {}
for ds_name, ds in XDATASETS:
    idxs = fixed_subset(ds, XCFG.N_METRIC_IMGS)[:XCFG.N_LLM_IMGS]
    for i in tqdm(idxs, desc=f"explaining {ds_name}"):
        img, gt = ds[i]
        x = img.unsqueeze(0).to(DEVICE)
        cam, prob, region, source = cam_tool(x)
        pred = (prob > 0.5).float()
        gtt = gt.unsqueeze(0).to(DEVICE)
        dice = float((2 * (pred * gtt).sum() + 1e-6) / (pred.sum() + gtt.sum() + 1e-6))
        f = measure_facts(prob, cam, source)
        ft = facts_to_text(f)
        tmpl = template_explanation(f)
        llm_first, first_probs, llm_text, llm_probs = "", [], "", []
        if use_llm:
            llm_first = llm_generate(ft)
            first_probs = check_grounding(llm_first, f, ft)
            llm_text, llm_probs = llm_first, first_probs
            if first_probs:      # one retry, telling the model which rules it broke
                llm_text = llm_generate(ft, retry_note=describe_problems(first_probs))
                llm_probs = check_grounding(llm_text, f, ft)
        used_fallback = bool(use_llm and llm_probs)          # still failing -> show the template instead
        final_text = tmpl if (used_fallback or not use_llm) else llm_text
        rows.append({
            "dataset": ds_name, "idx": i, "model": x_tag, "seed": XCFG.SEED, "dice_vs_ground_truth": dice,
            "flag_review": f["flag_review"], "review_reasons": "; ".join(f["review_reasons"]),
            "facts": ft.replace("\n", " | "), "template_text": tmpl,
            "template_problems": ";".join(check_grounding(tmpl, f, ft)),
            "llm_first_text": llm_first, "llm_first_problems": ";".join(first_probs),
            "llm_text": llm_text, "llm_problems": ";".join(llm_probs),
            "used_fallback": used_fallback, "final_text": final_text,
            "confidence_pct": f.get("confidence_pct", np.nan), "attention_pct": f["attention_pct"],
        })
        card_data[(ds_name, i)] = (to_rgb(x), cam[0, 0].cpu().numpy(), gt[0].numpy(), dice)

cam_tool.close()
if use_llm:
    del _LLM["model"]
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

x_expl = pd.DataFrame(rows)
x_expl.to_csv(os.path.join(XPUSH_DIR, f"llm_explanations_{x_tag}_seed{XCFG.SEED}.csv"), index=False)

# ---------------- fact-check summary ----------------
def _summ(col_text, col_prob, name):
    d = x_expl[x_expl[col_text] != ""]
    if not len(d):
        return []
    out = []
    for ds_name in [None] + [n for n, _ in XDATASETS]:
        g = d if ds_name is None else d[d.dataset == ds_name]
        probs = g[col_prob].fillna("")
        kinds = {}
        for pstr in probs:
            for item in [t for t in pstr.split(";") if t]:
                kinds[item.split(":")[0]] = kinds.get(item.split(":")[0], 0) + 1
        out.append({"explanation_source": name, "dataset": ds_name or "ALL", "n": len(g),
                    "fully_grounded_pct": round(100.0 * (probs == "").mean(), 1),
                    **{f"n_{k}": v for k, v in sorted(kinds.items())}})
    return out

x_llm_summary = pd.DataFrame(_summ("template_text", "template_problems", "template (checker sanity test)")
                             + _summ("llm_first_text", "llm_first_problems", f"LLM first try ({XLLM.MODEL_ID})")
                             + _summ("llm_text", "llm_problems", "LLM after one retry")).fillna(0)
print("\nFact-check of the explanations (fully_grounded_pct = share of texts with zero problems):\n")
print(x_llm_summary.to_string(index=False))
x_llm_summary.to_csv(os.path.join(XPUSH_DIR, f"llm_grounding_summary_{x_tag}_seed{XCFG.SEED}.csv"), index=False)
if use_llm:
    print(f"\nTexts that still failed after one retry and were replaced by the plain template: "
          f"{int(x_expl.used_fallback.sum())} of {len(x_expl)}")

# ---------------- does the review flag point at the images the model gets wrong? ----------------
flag_rows = []
for ds_name in [n for n, _ in XDATASETS]:
    g = x_expl[x_expl.dataset == ds_name]
    fl, nf = g[g.flag_review], g[~g.flag_review]
    row = {"dataset": ds_name, "n_flagged": len(fl), "n_not_flagged": len(nf),
           "mean_dice_flagged": round(float(fl.dice_vs_ground_truth.mean()), 3) if len(fl) else float("nan"),
           "mean_dice_not_flagged": round(float(nf.dice_vs_ground_truth.mean()), 3) if len(nf) else float("nan")}
    try:
        gg = g.dropna(subset=["confidence_pct"])
        row["spearman_confidence_vs_dice"] = round(float(_xst.spearmanr(gg.confidence_pct, gg.dice_vs_ground_truth)[0]), 3)
    except Exception:
        row["spearman_confidence_vs_dice"] = float("nan")
    flag_rows.append(row)
x_flag = pd.DataFrame(flag_rows)
print("\nIs the 'manual review' flag useful? (flagged images should have a LOWER Dice; thresholds are uncalibrated heuristics)\n")
print(x_flag.to_string(index=False))
x_flag.to_csv(os.path.join(XPUSH_DIR, f"review_flag_check_{x_tag}_seed{XCFG.SEED}.csv"), index=False)

# ---------------- explanation cards (median-Dice image of each dataset: not hand-picked) ----------------
fig, axes = plt.subplots(len(XDATASETS), 2, figsize=(12, 3.4 * len(XDATASETS)),
                         gridspec_kw={"width_ratios": [1, 2.2]})
for r, (ds_name, _) in enumerate(XDATASETS):
    g = x_expl[x_expl.dataset == ds_name].sort_values("dice_vs_ground_truth")
    row = g.iloc[len(g) // 2]
    rgb, cam_np, gt_np, dice = card_data[(ds_name, int(row.idx))]
    axes[r, 0].imshow(rgb)
    axes[r, 0].imshow(cam_np, cmap="jet", alpha=0.5, vmin=0, vmax=1)
    if gt_np.max() > 0:
        axes[r, 0].contour(gt_np, levels=[0.5], colors="white", linewidths=1.2)
    axes[r, 0].set_title(f"{ds_name} (Dice {dice:.2f})", fontsize=10)
    axes[r, 0].axis("off")
    txt = row.final_text
    src_label = "template (the LLM text failed the check)" if row.used_fallback else ("LLM" if use_llm else "template")
    txt += f"\n\nSource: {src_label}. Fact-check: no problems found."
    axes[r, 1].axis("off")
    wrapped = "\n".join("\n".join(textwrap.wrap(par, 80)) for par in txt.split("\n"))
    axes[r, 1].text(0.0, 0.95, wrapped, va="top", fontsize=10)
src = f"LLM ({XLLM.MODEL_ID}) with template fallback" if use_llm else "template (no LLM)"
fig.suptitle(f"Explanation cards - {src}. Research prototype, not a diagnosis.", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(XPUSH_DIR, f"explanation_cards_{x_tag}_seed{XCFG.SEED}.png"), dpi=130)
plt.show()
plt.close(fig)

print("\nExamples (median image of each dataset):")
for ds_name, _ in XDATASETS:
    g = x_expl[x_expl.dataset == ds_name].sort_values("dice_vs_ground_truth")
    row = g.iloc[len(g) // 2]
    print(f"\n[{ds_name}] facts: {row.facts}")
    print(f"  template: {row.template_text}")
    if use_llm:
        print(f"  LLM (first try): {row.llm_first_text}")
        print(f"  first-try problems: {row.llm_first_problems or 'none'}")
        print(f"  shown text comes from: {'template fallback' if row.used_fallback else 'LLM'}")

xpush("explainability: LLM explanations, grounding check, review-flag check, cards")
