"""Shared core: imports, configuration, push helpers, the BAMSF-Net model, losses and metrics.

Everything is configured with environment variables (set by the scripts' command-line flags), see README.md:
  BAMSF_WORK       output root (data, checkpoints, results); default /kaggle/working
  BAMSF_KVASIR     folder with Kvasir-SEG (images/ and masks/)
  BAMSF_ABLATION   full | no_edge | no_csaf | no_tricks
  BAMSF_SEEDS      comma-separated training seeds, default 0,1,2
  BAMSF_SMOKE      1 = tiny 2-epoch pipeline check
  BAMSF_PUSH       1 = also push results to a Kaggle dataset (needs KAGGLE_USERNAME / KAGGLE_KEY)
  BAMSF_HF_REPO    Hugging Face model repo that holds the checkpoints
  HF_TOKEN         Hugging Face token (optional for public repos)

The code in this file is the code of the original notebooks, section by section.
"""
# ============================================================
# 1. INSTALL & IMPORTS
# ============================================================
import sys, subprocess, os

def pip_install(pkgs, upgrade=False):
    cmd = [sys.executable, "-m", "pip", "install", "-q"]
    if upgrade:
        cmd.append("--upgrade")
    cmd += pkgs
    subprocess.run(cmd)

# Kaggle's base image already ships a recent huggingface_hub that transformers/
# diffusers/gradio depend on -- we deliberately do NOT pin/downgrade it here,
# since our own use of it (HfApi, create_repo, upload_file) is stable across
# recent versions and downgrading it breaks those other pre-installed packages.
if os.environ.get("BAMSF_AUTO_INSTALL") == "1":   # normally `pip install -r requirements.txt` is run once
    pip_install(["timm", "kaggle"])
# albumentations and albucore must be upgraded together as a matched pair --
# pinning only one of them (as an older version) leaves the other mismatched
# and breaks imports like `preserve_channel_dim`.
if os.environ.get("BAMSF_AUTO_INSTALL") == "1":
    pip_install(["albumentations", "albucore"], upgrade=True)

import os, glob, json, random, time, math, shutil
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
import albumentations as A
from albumentations.pytorch import ToTensorV2
import timm
from tqdm.auto import tqdm

def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

seed_everything(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", DEVICE)

WORK = os.environ.get("BAMSF_WORK", "/kaggle/working")   # where data, checkpoints and results are written

# ============================================================
# 2. CONFIG — edit these paths to match your Kaggle input dataset names
# ============================================================
class CFG:
    # ---- SMOKE TEST MODE -----------------------------------------------
    # Flip this to True to sanity-check the ENTIRE pipeline (data loading,
    # model forward pass, loss, training loop, evaluation, Kaggle/HF pushes)
    # in a couple of minutes instead of a full multi-hour run. When True,
    # EPOCHS and dataset sizes are auto-overridden below -- you never need
    # to remember to change them back; just flip SMOKE_TEST to False again.
    SMOKE_TEST = os.environ.get("BAMSF_SMOKE") == "1"         # True = 2-epoch pipeline check on a few images (separate Kaggle dataset)
    SMOKE_TEST_EPOCHS = 2
    SMOKE_TEST_MAX_IMAGES = 12  # cap per dataset (train pool + each test pool)

    # ---- raw data roots (EDIT to match your uploaded Kaggle datasets) ----
    RAW_ROOT_KVASIR   = os.environ.get("BAMSF_KVASIR", "/kaggle/input/datasets/sabikunnaharsinthia/kvasir-seg/Kvasir-SEG")
    # NOTE: ColonDB/ETIS come from the saadwazir/MedCAGD-Dataset-Collection HF mirror.
    # That mirror pre-splits each into train/val/test subfolders (each with images/ + masks/).
    # We deliberately IGNORE that split and pool ALL of it back together, because standard
    # polyp-segmentation protocol uses the ENTIRE ColonDB and ENTIRE ETIS as held-out
    # generalization test sets (no training on them) -- see load_colondb_pairs/load_etis_pairs below.
    RAW_ROOT_COLONDB  = os.path.join(WORK, "polyp_data", "ColonDB")
    RAW_ROOT_ETIS     = os.path.join(WORK, "polyp_data", "ETIS")
    # CVC-ClinicDB is added to the TRAINING pool (not evaluated on) to match
    # the standard PraNet protocol and give the model a second imaging
    # domain -- this is the single biggest lever for closing the ColonDB
    # generalization gap (different scanner/lighting than Kvasir alone).
    RAW_ROOT_CLINICDB = os.path.join(WORK, "polyp_data", "ClinicDB")

    # ---- training ----
    IMG_SIZE      = 352
    BATCH_SIZE    = int(os.environ.get("BAMSF_BATCH", "16"))
    EPOCHS        = 60
    LR            = 1e-4
    WEIGHT_DECAY  = 1e-4
    WARMUP_EPOCHS = 3
    VAL_SPLIT     = 0.12          # held-out fraction of Kvasir-SEG for val/test
    ENCODER_NAME  = "pvt_v2_b2"   # timm backbone; falls back to resnet50 if unavailable
    USE_TTA_FINAL_EVAL = True  # flip-averaged predictions for the FINAL reported Dice/IoU only
    TTA_SCALES = (0.85, 1.0, 1.15)  # multi-scale TTA: relative scales averaged alongside flips

    # ---- IMPROVED TRAINING RECIPE (one switch) ----------------------------
    # True  = EMA weights + multi-scale training + domain-gap augmentation
    #         (incl. colour exchange) + higher decoder learning rate.
    # False = the original baseline recipe, kept for comparison / ablation.
    IMPROVED         = True

    # ---- ABLATION STUDY (one switch) --------------------------------------
    # "full"      : the complete model + recipe (already trained: results tagged "improved")
    # "no_edge"   : remove the boundary/edge head and its loss     -> does the edge head help?
    # "no_csaf"   : replace CSAF attention fusion with a plain add -> does the attention fusion help?
    # "no_tricks" : full architecture, original training recipe   -> how much comes from the recipe?
    #               (no EMA, no multi-scale training, no extra augmentation, single LR, 60 epochs)
    ABLATION         = os.environ.get("BAMSF_ABLATION", "full")   # full | no_edge | no_csaf | no_tricks
    SEEDS            = tuple(int(s) for s in os.environ.get("BAMSF_SEEDS", "0,1,2").split(","))  # one full training run per seed; the claim uses all of them
    SEED             = SEEDS[0]   # current seed (set automatically inside the seed loop)
    SKIP_DONE_SEEDS  = True       # resume: seeds whose results are already in the Kaggle dataset are skipped
    IMPROVED_EPOCHS  = 80      # stronger augmentation needs a bit longer training
    EMA_DECAY        = 0.999
    MS_TRAIN_SCALES  = (0.75, 1.0, 1.25)
    DECODER_LR_MULT  = 5.0     # decoder/new layers get LR * this; pretrained encoder keeps LR
    COLOR_EXCHANGE_P = 0.5
    NUM_WORKERS   = int(os.environ.get("BAMSF_WORKERS", "2"))
    CKPT_DIR      = os.path.join(WORK, "checkpoints")
    RESULTS_DIR   = os.path.join(WORK, "results")

    # ---- Kaggle / HF push targets (EDIT username/slugs to your own) ----
    KAGGLE_DATASET_SLUG = "polyp-seg-bamsfnet-results"   # -> {username}/{slug}
    KAGGLE_DATASET_TITLE = "BAMSF-Net Polyp Seg Results"   # one fixed title for all stages
    HF_REPO_ID           = None  # set at runtime to f"{hf_username}/bamsfnet-polyp-seg"

os.makedirs(CFG.CKPT_DIR, exist_ok=True)
os.makedirs(CFG.RESULTS_DIR, exist_ok=True)

# ---- Recipe / seed bookkeeping (applied BEFORE the smoke-test overrides) ----
_ABLATIONS = {
    #  name        recipe tag        IMPROVED  edge head  CSAF
    "full":      ("improved",        True,     True,      True),
    "no_edge":   ("abl_no_edge",     True,     False,     True),
    "no_csaf":   ("abl_no_csaf",     True,     True,      False),
    "no_tricks": ("abl_no_tricks",   False,    True,      True),
}
assert CFG.ABLATION in _ABLATIONS, f"CFG.ABLATION must be one of {list(_ABLATIONS)}"
CFG.RECIPE, CFG.IMPROVED, CFG.USE_EDGE_HEAD, CFG.USE_CSAF = _ABLATIONS[CFG.ABLATION]
if CFG.IMPROVED:
    CFG.EPOCHS = CFG.IMPROVED_EPOCHS
print(f"Ablation: {CFG.ABLATION} -> files tagged '{CFG.RECIPE}' | "
      f"edge head={CFG.USE_EDGE_HEAD} | CSAF={CFG.USE_CSAF} | improved recipe={CFG.IMPROVED}")

def set_run(seed):
    # Point every seed-dependent setting (tags, checkpoint name, RNGs) at this seed.
    CFG.SEED      = seed
    CFG.RUN_TAG   = f"{CFG.RECIPE}_seed{seed}"
    CFG.CKPT_NAME = f"bamsfnet_{CFG.RUN_TAG}.pth"
    seed_everything(seed)

set_run(CFG.SEEDS[0])
print(f"Recipe: {CFG.RECIPE} | seeds: {CFG.SEEDS} | epochs per seed: {CFG.EPOCHS}")

# ---- Apply smoke-test overrides (single source of truth: CFG.SMOKE_TEST) ----
if CFG.SMOKE_TEST:
    CFG.EPOCHS = CFG.SMOKE_TEST_EPOCHS
    CFG.BATCH_SIZE = min(CFG.BATCH_SIZE, 4)  # avoid zero-batch DataLoader with a tiny capped pool
    CFG.KAGGLE_DATASET_SLUG = CFG.KAGGLE_DATASET_SLUG + "-smoketest"
    CFG.KAGGLE_DATASET_TITLE = CFG.KAGGLE_DATASET_TITLE + " Smoke"
    print(f"SMOKE TEST MODE ON  ->  EPOCHS={CFG.EPOCHS}, BATCH_SIZE={CFG.BATCH_SIZE}, "
          f"max {CFG.SMOKE_TEST_MAX_IMAGES} images/dataset, "
          f"pushing to '{CFG.KAGGLE_DATASET_SLUG}' (kept separate from your real results dataset).")
else:
    print(f"FULL RUN MODE  ->  EPOCHS={CFG.EPOCHS}, full datasets, "
          f"pushing to '{CFG.KAGGLE_DATASET_SLUG}'.")

# ============================================================
# 3. AUTH (KAGGLE_USERNAME / KAGGLE_KEY / HF_TOKEN) + PUSH HELPERS
# ============================================================
# Preferred: store these as Kaggle "Secrets" (Add-ons > Secrets) and load them
# here. Falls back to plain env vars if already set in the environment.
try:
    from kaggle_secrets import UserSecretsClient
    _secrets = UserSecretsClient()
    for key in ["KAGGLE_USERNAME", "KAGGLE_KEY", "HF_TOKEN"]:
        try:
            os.environ[key] = _secrets.get_secret(key)
        except Exception:
            pass
except Exception:
    pass

# Pushing results to a Kaggle dataset / Hugging Face is OFF by default (results are written to disk and
# zipped by tools/make_results_zip.py). Set BAMSF_PUSH=1 to also push to Kaggle after every stage.
PUSH = os.environ.get("BAMSF_PUSH", "0") == "1"
if PUSH:
    assert "KAGGLE_USERNAME" in os.environ and "KAGGLE_KEY" in os.environ, \
        "BAMSF_PUSH=1 needs KAGGLE_USERNAME / KAGGLE_KEY (Kaggle Secrets or environment variables)."

KAGGLE_USERNAME = os.environ.get("KAGGLE_USERNAME", "")
HF_TOKEN = os.environ.get("HF_TOKEN")

# IMPORTANT: your Hugging Face username is NOT necessarily the same as your
# Kaggle username. Fetch the real one from the token itself via whoami(),
# instead of guessing -- guessing wrong causes a 403 "no rights to create a
# model under this namespace" error later.
HF_USERNAME = None
if HF_TOKEN:
    try:
        from huggingface_hub import HfApi
        HF_USERNAME = HfApi().whoami(token=HF_TOKEN)["name"]
        print(f"Authenticated to Hugging Face as: {HF_USERNAME}")
    except Exception as e:
        print(f"Could not verify HF_TOKEN identity ({e}) -- HF push will be skipped.")
        HF_TOKEN = None

if os.environ.get("BAMSF_HF_REPO"):          # e.g. Sinthia00/bamsfnet-polyp-seg
    CFG.HF_REPO_ID = os.environ["BAMSF_HF_REPO"]
elif CFG.HF_REPO_ID is None and HF_USERNAME:
    CFG.HF_REPO_ID = f"{HF_USERNAME}/bamsfnet-polyp-seg"

def push_dir_as_kaggle_dataset(local_dir: str, slug: str, title: str, message: str):
    # Try a new version first (works if the dataset exists); otherwise create it.
    # Returns True only if Kaggle really accepted the upload.
    if not PUSH:
        return False
    meta = {
        "title": title,
        "id": f"{KAGGLE_USERNAME}/{slug}",
        "licenses": [{"name": "CC0-1.0"}],
    }
    with open(os.path.join(local_dir, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f)

    ver = subprocess.run(
        ["kaggle", "datasets", "version", "-p", local_dir, "-m", message, "-r", "zip"],
        capture_output=True, text=True,
    )
    ver_out = ver.stdout + ver.stderr
    if ver.returncode == 0 and "error" not in ver_out.lower():
        print(ver_out)
        return True

    create = subprocess.run(
        ["kaggle", "datasets", "create", "-p", local_dir, "-r", "zip"],
        capture_output=True, text=True,
    )
    create_out = create.stdout + create.stderr
    print(create_out)
    if create.returncode != 0 or "error" in create_out.lower():
        print("KAGGLE PUSH FAILED - see message above.")
        return False
    return True

def push_file_to_hf(local_path: str, repo_id: str, repo_type: str = "model"):
    if not HF_TOKEN:
        print("HF_TOKEN not set — skipping Hugging Face push.")
        return
    from huggingface_hub import HfApi, create_repo
    api = HfApi(token=HF_TOKEN)
    try:
        create_repo(repo_id, token=HF_TOKEN, repo_type=repo_type, exist_ok=True)
    except Exception as e:
        # Don't attempt the upload if the repo couldn't be created/verified --
        # doing so just re-raises the same error as an ugly uncaught traceback.
        print(f"HF push SKIPPED — could not create/access repo '{repo_id}': {e}")
        print("Check that HF_TOKEN has 'write' scope and that the namespace "
              "matches your actual Hugging Face account (see HF_USERNAME above).")
        return
    try:
        api.upload_file(
            path_or_fileobj=local_path,
            path_in_repo=os.path.basename(local_path),
            repo_id=repo_id,
            repo_type=repo_type,
            token=HF_TOKEN,
        )
        print(f"Pushed {local_path} -> https://huggingface.co/{repo_id}")
    except Exception as e:
        print(f"HF push FAILED during upload: {e}")

_PUSH_DIR_SYNCED = False

def _sync_previous_runs(push_dir):
    # A Kaggle dataset version contains ONLY the files uploaded with it. Pull the
    # latest version first so results from earlier runs/seeds are carried forward
    # instead of disappearing when this session pushes a new version.
    if not PUSH:
        return
    r = subprocess.run(
        ["kaggle", "datasets", "download", "-d", f"{KAGGLE_USERNAME}/{CFG.KAGGLE_DATASET_SLUG}",
         "-p", push_dir, "--unzip", "-q"],
        capture_output=True, text=True,
    )
    if r.returncode == 0:
        kept = [f for f in os.listdir(push_dir) if f.endswith(".csv")]
        print(f"Pulled {len(kept)} CSV(s) from earlier runs so they are kept in the next version.")
    else:
        print("No earlier results to pull (first push for this dataset, or download failed) - continuing.")

def stage_push(df: pd.DataFrame, csv_name: str, kaggle_title: str, message: str, tagged: bool = True):
    # Save df -> csv in ONE shared folder -> push that folder as a versioned Kaggle
    # dataset. Files are tagged with the recipe + seed (e.g. final_results_improved_seed42.csv)
    # so several runs can live side by side in the same dataset.
    # (kaggle_title is kept for compatibility; the dataset title is fixed in CFG.)
    global _PUSH_DIR_SYNCED
    push_dir = os.path.join(CFG.RESULTS_DIR, "kaggle_push")
    os.makedirs(push_dir, exist_ok=True)
    if not _PUSH_DIR_SYNCED:
        _sync_previous_runs(push_dir)
        _PUSH_DIR_SYNCED = True
    if tagged:
        csv_name = csv_name.replace(".csv", f"_{CFG.RUN_TAG}.csv")
    message = f"[{CFG.RUN_TAG}] {message}"
    csv_path = os.path.join(push_dir, csv_name)
    df.to_csv(csv_path, index=False)
    ok = push_dir_as_kaggle_dataset(push_dir, CFG.KAGGLE_DATASET_SLUG, CFG.KAGGLE_DATASET_TITLE, message)
    if ok:
        print(f"Stage result pushed to Kaggle: {csv_path}")
    elif PUSH:
        print(f"Stage result SAVED LOCALLY ONLY (Kaggle push failed): {csv_path}")
    else:
        print(f"Stage result saved: {csv_path}")
    return csv_path

# ============================================================
# 6. MODEL — BAMSF-Net (Boundary-Aware Multi-Scale Fusion Network)
#
# Design (inspired by, but not copied from, PraNet/Polyp-PVT):
#   - Pretrained transformer encoder (PVTv2-b2) -> 4 multi-scale feature maps
#   - Channel-Spatial Attention Fusion (CSAF) block at every decoder stage
#     (SE-style channel gate + spatial gate, applied to the concatenation of
#      the upsampled decoder feature and the matching encoder skip)
#   - Deep supervision: an auxiliary mask head after every decoder stage
#   - Boundary head: predicts an edge map from the finest-resolution decoder
#     feature; the edge map is added back as a residual gate on the final
#     mask logits before the last conv (this is the part current public SOTA
#     code does NOT do explicitly, and it is the part expected to help most
#     on ColonDB/ETIS where boundaries are ambiguous)
# ============================================================

class CSAF(nn.Module):
    '''Channel + spatial attention fusion of two feature maps of equal shape.'''
    def __init__(self, channels, reduction=8):
        super().__init__()
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels // reduction, 1),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid(),
        )
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x_high, x_skip):
        x = x_high + x_skip
        x = x * self.channel_gate(x)
        avg_pool = x.mean(dim=1, keepdim=True)
        max_pool, _ = x.max(dim=1, keepdim=True)
        spatial = self.spatial_gate(torch.cat([avg_pool, max_pool], dim=1))
        x = x * spatial
        return self.fuse(x)


class PlainFusion(nn.Module):
    '''Ablation stand-in for CSAF: same add + conv, but no channel/spatial attention.'''
    def __init__(self, channels):
        super().__init__()
        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x_high, x_skip):
        return self.fuse(x_high + x_skip)


class DecoderStage(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch, use_csaf=True):
        super().__init__()
        self.reduce = nn.Conv2d(in_ch, skip_ch, 1)
        self.csaf = CSAF(skip_ch) if use_csaf else PlainFusion(skip_ch)
        self.out_conv = nn.Sequential(
            nn.Conv2d(skip_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = self.reduce(x)
        x = self.csaf(x, skip)
        return self.out_conv(x)


class BAMSFNet(nn.Module):
    def __init__(self, encoder_name=CFG.ENCODER_NAME, pretrained=True, decoder_ch=64,
                 use_edge=None, use_csaf=None):
        super().__init__()
        # Ablation switches default to the current CFG setting
        self.use_edge = CFG.USE_EDGE_HEAD if use_edge is None else use_edge
        use_csaf = CFG.USE_CSAF if use_csaf is None else use_csaf
        try:
            self.encoder = timm.create_model(
                encoder_name, pretrained=(pretrained and os.environ.get("BAMSF_NO_PRETRAINED") != "1"), features_only=True
            )
        except Exception as e:
            print(f"Falling back to resnet50 encoder ({e})")
            encoder_name = "resnet50"
            self.encoder = timm.create_model(
                encoder_name, pretrained=(pretrained and os.environ.get("BAMSF_NO_PRETRAINED") != "1"), features_only=True
            )
        chs = self.encoder.feature_info.channels()   # e.g. 4 stages, shallow->deep
        assert len(chs) >= 4, "Encoder must expose >=4 feature stages."
        c1, c2, c3, c4 = chs[-4:]

        self.proj4 = nn.Conv2d(c4, decoder_ch, 1)
        self.dec3 = DecoderStage(decoder_ch, c3, decoder_ch, use_csaf)
        self.dec2 = DecoderStage(decoder_ch, c2, decoder_ch, use_csaf)
        self.dec1 = DecoderStage(decoder_ch, c1, decoder_ch, use_csaf)

        # deep supervision heads
        self.head4 = nn.Conv2d(decoder_ch, 1, 1)
        self.head3 = nn.Conv2d(decoder_ch, 1, 1)
        self.head2 = nn.Conv2d(decoder_ch, 1, 1)

        # boundary (edge) head off the finest decoder feature (absent in the no_edge ablation)
        if self.use_edge:
            self.edge_head = nn.Sequential(
                nn.Conv2d(decoder_ch, decoder_ch // 2, 3, padding=1),
                nn.BatchNorm2d(decoder_ch // 2),
                nn.ReLU(inplace=True),
                nn.Conv2d(decoder_ch // 2, 1, 1),
            )
            self.edge_gate = nn.Conv2d(1, 1, 1)
        # final mask head, refined by the edge map via a residual gate
        self.mask_head = nn.Conv2d(decoder_ch, 1, 1)

    def forward(self, x):
        in_size = x.shape[-2:]
        feats = self.encoder(x)[-4:]     # shallow -> deep
        f1, f2, f3, f4 = feats

        d4 = self.proj4(f4)
        d3 = self.dec3(d4, f3)
        d2 = self.dec2(d3, f2)
        d1 = self.dec1(d2, f1)

        mask_logits = self.mask_head(d1)
        if self.use_edge:
            edge_logits = self.edge_head(d1)
            mask_logits = mask_logits + self.edge_gate(edge_logits)

        out = {
            "mask":  F.interpolate(mask_logits,  size=in_size, mode="bilinear", align_corners=False),
            "aux4":  F.interpolate(self.head4(d4), size=in_size, mode="bilinear", align_corners=False),
            "aux3":  F.interpolate(self.head3(d3), size=in_size, mode="bilinear", align_corners=False),
            "aux2":  F.interpolate(self.head2(d2), size=in_size, mode="bilinear", align_corners=False),
        }
        if self.use_edge:
            out["edge"] = F.interpolate(edge_logits, size=in_size, mode="bilinear", align_corners=False)
        return out



# ============================================================
# 7. LOSSES
#    structure_loss = weighted BCE + weighted IoU (standard in this
#    literature, e.g. used by PraNet/Polyp-PVT — reused deliberately so our
#    Dice/IoU numbers are trained under the same objective as prior SOTA
#    and any gain is attributable to the architecture, not the loss).
#    boundary_loss  = Dice loss between predicted edge map and the Sobel
#    gradient of the ground-truth mask (this part is new to our model).
# ============================================================

def structure_loss(pred, target):
    weit = 1 + 5 * torch.abs(F.avg_pool2d(target, kernel_size=31, stride=1, padding=15) - target)
    wbce = F.binary_cross_entropy_with_logits(pred, target, reduction="none")
    wbce = (weit * wbce).sum(dim=(2, 3)) / weit.sum(dim=(2, 3))

    pred_sig = torch.sigmoid(pred)
    inter = ((pred_sig * target) * weit).sum(dim=(2, 3))
    union = ((pred_sig + target) * weit).sum(dim=(2, 3))
    wiou = 1 - (inter + 1) / (union - inter + 1)
    return (wbce + wiou).mean()

_sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]], dtype=torch.float32).view(1,1,3,3)
_sobel_y = torch.tensor([[1,2,1],[0,0,0],[-1,-2,-1]], dtype=torch.float32).view(1,1,3,3)

def mask_to_edge(mask):
    sx = _sobel_x.to(mask.device)
    sy = _sobel_y.to(mask.device)
    gx = F.conv2d(mask, sx, padding=1)
    gy = F.conv2d(mask, sy, padding=1)
    edge = torch.sqrt(gx ** 2 + gy ** 2 + 1e-6)
    return (edge > 0.1).float()

def boundary_loss(edge_logits, target_mask):
    target_edge = mask_to_edge(target_mask)
    pred_sig = torch.sigmoid(edge_logits)
    inter = (pred_sig * target_edge).sum(dim=(2, 3))
    union = pred_sig.sum(dim=(2, 3)) + target_edge.sum(dim=(2, 3))
    dice = 1 - (2 * inter + 1) / (union + 1)
    return dice.mean()

def total_loss(outputs, target):
    l_main = structure_loss(outputs["mask"], target)
    l_aux  = (structure_loss(outputs["aux4"], target)
              + structure_loss(outputs["aux3"], target)
              + structure_loss(outputs["aux2"], target)) / 3
    loss = l_main + 0.4 * l_aux
    if "edge" in outputs:                      # absent in the no_edge ablation
        loss = loss + 0.3 * boundary_loss(outputs["edge"], target)
    return loss

# ============================================================
# 8. METRICS
# ============================================================
@torch.no_grad()
def dice_iou(pred, target, from_logits=True, eps=1e-6):
    prob = torch.sigmoid(pred) if from_logits else pred
    pred_bin = (prob > 0.5).float()
    inter = (pred_bin * target).sum(dim=(1,2,3))
    union = pred_bin.sum(dim=(1,2,3)) + target.sum(dim=(1,2,3))
    dice = (2 * inter + eps) / (union + eps)
    iou  = (inter + eps) / (union - inter + eps)
    return dice, iou

@torch.no_grad()
def tta_predict(model, imgs, scales=CFG.TTA_SCALES):
    """Multi-scale + flip-averaged probability map. For each scale in
    `scales`, the image is resized, run through the model in 4 flip
    variants (identity/h-flip/v-flip/both), each prediction resized back to
    the original resolution, and everything is averaged together. No
    retraining needed -- this is purely an inference-time ensemble. With 3
    scales this is 12 forward passes per image (only used for the FINAL
    reported numbers, not during per-epoch validation, to keep training fast)."""
    base_size = imgs.shape[-2:]
    probs = []

    for scale in scales:
        if scale != 1.0:
            h = max(32, int(round(base_size[0] * scale / 32)) * 32)  # keep divisible by 32
            w = max(32, int(round(base_size[1] * scale / 32)) * 32)
            imgs_s = F.interpolate(imgs, size=(h, w), mode="bilinear", align_corners=False)
        else:
            imgs_s = imgs

        for flip_dims in ([], [3], [2], [2, 3]):
            x = torch.flip(imgs_s, dims=flip_dims) if flip_dims else imgs_s
            out = model(x)["mask"]
            prob = torch.sigmoid(out)
            if flip_dims:
                prob = torch.flip(prob, dims=flip_dims)
            if scale != 1.0:
                prob = F.interpolate(prob, size=base_size, mode="bilinear", align_corners=False)
            probs.append(prob)

    return torch.stack(probs, dim=0).mean(dim=0)

@torch.no_grad()
def evaluate(model, loader, use_tta=False):
    model.eval()
    dices, ious = [], []
    for imgs, masks in loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        if use_tta:
            prob = tta_predict(model, imgs)
            d, i = dice_iou(prob, masks, from_logits=False)
        else:
            out = model(imgs)
            d, i = dice_iou(out["mask"], masks, from_logits=True)
        dices.append(d.cpu()); ious.append(i.cpu())
    if len(dices) == 0:
        raise RuntimeError(
            "evaluate() got zero batches from this loader -- the underlying "
            "dataset is empty. If this is ColonDB/ETIS/ClinicDB, /kaggle/working "
            "was likely wiped by a session restart; re-run the download cell "
            "(3b) before evaluating again."
        )
    dices = torch.cat(dices); ious = torch.cat(ious)
    return dices.mean().item(), ious.mean().item()

# make every top-level name (including _private helpers) available to `from ... import *`
__all__ = [_n for _n in dir() if not _n.startswith('__')]
