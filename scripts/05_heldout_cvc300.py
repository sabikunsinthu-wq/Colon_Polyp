#!/usr/bin/env python
"""One-time evaluation of the three trained full models on CVC-300 (never used in design) and an ETIS sanity check.
Downloads the standard PraNet TestDataset from Hugging Face."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamsfnet.cli import parse

_a = parse(__doc__)
from bamsfnet.core import *

# ============================================================
# 4. DOWNLOAD THE STANDARD PRANET TEST SETS (only TestDataset; ~400 MB) AND BUILD THE LOADERS
# ============================================================
import zipfile
from huggingface_hub import hf_hub_download

PRANET_HF_REPO = "Zyna1121/lightpranet-polyp-data"
PRANET_DIR = os.path.join(WORK, "pranet_data")
_test_root = os.path.join(PRANET_DIR, "TestDataset")
import shutil

_IMG_DIRS, _MASK_DIRS = ("images", "image", "img", "Images"), ("masks", "mask", "GT", "Masks", "gt")

def _find_dir(root, names):
    names = [n.lower() for n in ([names] if isinstance(names, str) else names)]
    for dp, dn, _ in os.walk(root):
        for d in dn:
            if d.lower() in names:
                return os.path.join(dp, d)
    return None

if _find_dir(PRANET_DIR, ["CVC-300", "EndoScene"]) is None:
    os.makedirs(PRANET_DIR, exist_ok=True)
    zp = hf_hub_download(repo_id=PRANET_HF_REPO, repo_type="dataset", filename="TestDataset.zip",
                         local_dir=os.path.join(WORK, "_pranet_zips"), token=HF_TOKEN)
    with zipfile.ZipFile(zp) as z:
        z.extractall(PRANET_DIR)
    shutil.rmtree(os.path.join(PRANET_DIR, "__MACOSX"), ignore_errors=True)
    os.remove(zp)

def _paired(root, names):
    d = _find_dir(PRANET_DIR, names)
    assert d is not None, f"{names} not found under {PRANET_DIR}"
    idir = next(os.path.join(d, n) for n in _IMG_DIRS if os.path.isdir(os.path.join(d, n)))
    mdir = next(os.path.join(d, n) for n in _MASK_DIRS if os.path.isdir(os.path.join(d, n)))
    pairs = []
    for ip in sorted(glob.glob(os.path.join(idir, "*"))):
        stem = os.path.splitext(os.path.basename(ip))[0]
        cands = glob.glob(os.path.join(mdir, stem + ".*"))
        if cands:
            pairs.append((ip, cands[0]))
    return pairs

eval_tf = A.Compose([
    A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

class PolypDataset(Dataset):
    def __init__(self, pairs, transform):
        self.pairs, self.transform = pairs, transform
    def __len__(self): return len(self.pairs)
    def __getitem__(self, idx):
        ip, mp = self.pairs[idx]
        img = cv2.cvtColor(cv2.imread(ip), cv2.COLOR_BGR2RGB)
        mask = (cv2.imread(mp, cv2.IMREAD_GRAYSCALE) > 127).astype(np.float32)
        aug = self.transform(image=img, mask=mask)
        return aug["image"], aug["mask"].unsqueeze(0).float()

HELD = {}
for name, folder in [("CVC-300 (held-out)", ["CVC-300", "EndoScene"]), ("ETIS (sanity check)", ["ETIS-LaribPolypDB", "ETIS"])]:
    pairs = _paired(PRANET_DIR, folder)
    HELD[name] = DataLoader(PolypDataset(pairs, eval_tf), batch_size=8, shuffle=False, num_workers=2)
    print(f"{name}: {len(pairs)} images")
assert len(HELD["CVC-300 (held-out)"].dataset) == 60, "CVC-300 should have 60 images"
assert len(HELD["ETIS (sanity check)"].dataset) == 196, "ETIS should have 196 images"
# ============================================================
# 6. LOAD CHECKPOINTS FROM HUGGING FACE
# ============================================================
def get_checkpoint(tag, seed):
    name = f"bamsfnet_{tag}_seed{seed}.pth"
    local = os.path.join(CFG.CKPT_DIR, name)
    if os.path.exists(local):
        return local
    assert CFG.HF_REPO_ID, "HF_TOKEN / HF_REPO_ID missing: add HF_TOKEN as a Kaggle Secret."
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=CFG.HF_REPO_ID, filename=name, token=HF_TOKEN, local_dir=CFG.CKPT_DIR)

def load_trained(tag, seed):
    m = BAMSFNet(pretrained=False, use_edge=True, use_csaf=True).to(DEVICE)
    m.load_state_dict(torch.load(get_checkpoint(tag, seed), map_location=DEVICE))
    m.eval()
    return m
print("Checkpoint loader ready.")
# ============================================================
# 7. EVALUATE: per-seed Dice / IoU on CVC-300 (held-out) and ETIS (sanity check), without and with TTA
# ============================================================
@torch.no_grad()
def per_image_dice(model, loader, use_tta):
    ds = []
    for imgs, masks in loader:
        imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
        if use_tta:
            d, i = dice_iou(tta_predict(model, imgs), masks, from_logits=False)
        else:
            d, i = dice_iou(model(imgs)["mask"], masks, from_logits=True)
        ds.append(torch.stack([d, i], 1).cpu())
    return torch.cat(ds).numpy()          # [n_images, 2] = dice, iou

rows, per_img = [], []
for seed in CFG.SEEDS:
    m = load_trained("improved", seed)
    for ds_name, loader in HELD.items():
        for tta in (False, True):
            a = per_image_dice(m, loader, tta)
            rows.append(dict(seed=seed, dataset=ds_name, tta=tta, dice=a[:,0].mean(), iou=a[:,1].mean(), n=len(a)))
            for k, (d, i) in enumerate(a):
                per_img.append(dict(seed=seed, dataset=ds_name, tta=tta, image=k, dice=float(d), iou=float(i)))
    print(f"seed {seed}: done")
    del m
    torch.cuda.empty_cache()

res = pd.DataFrame(rows)
per_img_df = pd.DataFrame(per_img)
res.to_csv(os.path.join(CFG.RESULTS_DIR, "heldout_results.csv"), index=False)
per_img_df.to_csv(os.path.join(CFG.RESULTS_DIR, "heldout_per_image.csv"), index=False)

print("\nPer-seed results:")
print(res.round(4).to_string(index=False))
print("\nMean +/- std over seeds:")
summ = (res.groupby(["dataset", "tta"])[["dice", "iou"]]
           .agg(["mean", "std"]).round(4))
print(summ.to_string())
# ============================================================
# 8. SANITY CHECK AND PUSH
# ============================================================
etis0 = res[(res.dataset.str.startswith("ETIS")) & (res.seed == 0) & (res.tta == False)].dice.iloc[0]
print(f"ETIS seed 0 without TTA: {etis0:.4f}   (earlier result in the paper pipeline: 0.8378)")
print("SANITY CHECK:", "OK, pipeline matches" if abs(etis0 - 0.8378) < 0.004 else
      "MISMATCH, tell me before using the CVC-300 numbers")

push_dir = os.path.join(CFG.RESULTS_DIR, "kaggle_push")
os.makedirs(push_dir, exist_ok=True)
CFG.RUN_TAG = "heldout"
try:
    stage_push(res, "heldout_results.csv", CFG.KAGGLE_DATASET_TITLE, "held-out CVC-300 evaluation", tagged=False)
    stage_push(per_img_df, "heldout_per_image.csv", CFG.KAGGLE_DATASET_TITLE, "held-out per-image results", tagged=False)
except Exception as e:
    print("Kaggle push failed (results are still printed above):", e)

print("\n===== COPY EVERYTHING FROM HERE =====")
print(res.round(4).to_string(index=False))
print(summ.to_string())
print("===== END =====")
