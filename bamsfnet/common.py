"""Data loading, splits, and the training / evaluation functions (needs the datasets on disk)."""
from bamsfnet.core import *

# ============================================================
# 3b. AUTO-DOWNLOAD ColonDB + ETIS FROM HUGGING FACE (skipped if already present)
# ============================================================
from huggingface_hub import snapshot_download

HF_DATA_REPO = "saadwazir/MedCAGD-Dataset-Collection"
POLYP_DATA_DIR = os.path.join(WORK, "polyp_data")

def ensure_hf_dataset(folder_name):
    target = os.path.join(POLYP_DATA_DIR, folder_name)
    n_existing = sum(len(files) for _, _, files in os.walk(target)) if os.path.isdir(target) else 0
    if n_existing > 0:
        print(f"{folder_name}: already present ({n_existing} files), skipping download.")
        return
    print(f"{folder_name}: downloading from {HF_DATA_REPO} ...")
    snapshot_download(
        repo_id=HF_DATA_REPO,
        repo_type="dataset",
        local_dir=POLYP_DATA_DIR,
        allow_patterns=[f"{folder_name}/**"],
        token=HF_TOKEN,  # None is fine; a token just gives higher rate limits
    )
    n_after = sum(len(files) for _, _, files in os.walk(target))
    print(f"{folder_name}: done ({n_after} files).")

for _name in ["ColonDB", "ETIS", "ClinicDB"]:
    ensure_hf_dataset(_name)

# ============================================================
# 4. DATA LOADING
# ============================================================
def _paired_files(img_dir, mask_dir, img_exts=(".jpg",".jpeg",".png",".tif",".bmp")):
    imgs = []
    for ext in img_exts:
        imgs += glob.glob(os.path.join(img_dir, f"*{ext}"))
    imgs = sorted(imgs)
    pairs = []
    mask_files = {}
    for ext in img_exts:
        for m in glob.glob(os.path.join(mask_dir, f"*{ext}")):
            mask_files[os.path.splitext(os.path.basename(m))[0]] = m
    for img_path in imgs:
        stem = os.path.splitext(os.path.basename(img_path))[0]
        if stem in mask_files:
            pairs.append((img_path, mask_files[stem]))
    return pairs

def load_kvasir_pairs(root):
    return _paired_files(os.path.join(root, "images"), os.path.join(root, "masks"))

def load_split_pairs_pooled(root, splits=("train", "val", "test")):
    """MedCAGD-Dataset-Collection layout: root/{train,val,test}/{images,masks}/*.png
    We pool every split together because ColonDB/ETIS are used in full as
    held-out generalization test sets (never trained on) under the standard
    PraNet protocol -- so the train/val/test split THIS mirror ships with is
    irrelevant to us and must not leak into our own Kvasir-only training run."""
    pairs = []
    for split in splits:
        img_dir = os.path.join(root, split, "images")
        mask_dir = os.path.join(root, split, "masks")
        if os.path.isdir(img_dir) and os.path.isdir(mask_dir):
            pairs.extend(_paired_files(img_dir, mask_dir))
    return pairs

def load_colondb_pairs(root):
    return load_split_pairs_pooled(root)

def load_etis_pairs(root):
    return load_split_pairs_pooled(root)

def load_clinicdb_pairs(root):
    # Pooled the same way -- but unlike ColonDB/ETIS, this pool goes into
    # TRAINING (see CFG.RAW_ROOT_CLINICDB comment), not evaluation.
    return load_split_pairs_pooled(root)


def _aug(ctor, p, new_kwargs, old_kwargs):
    # albumentations 2.x renamed many arguments; try the new names, fall back to 1.x names.
    try:
        return ctor(**new_kwargs, p=p)
    except Exception:
        return ctor(**old_kwargs, p=p)

_base_aug = [
    A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=15, p=0.5),
    A.OneOf([
        A.RandomBrightnessContrast(p=1.0),
        A.HueSaturationValue(p=1.0),
        A.CLAHE(p=1.0),
    ], p=0.4),
    A.GaussNoise(p=0.2),
]

# Extra augmentation aimed at the ColonDB/ETIS domain gap: older/blurrier video,
# compression artefacts, different colour/lighting, and occlusions.
_domain_gap_aug = [
    A.OneOf([
        A.MotionBlur(p=1.0),
        A.GaussianBlur(p=1.0),
        _aug(A.Downscale, 1.0, {"scale_range": (0.5, 0.9)}, {"scale_min": 0.5, "scale_max": 0.9}),
    ], p=0.3),
    _aug(A.ImageCompression, 0.2, {"quality_range": (40, 90)}, {"quality_lower": 40, "quality_upper": 90}),
    A.OneOf([
        A.HueSaturationValue(hue_shift_limit=10, sat_shift_limit=30, val_shift_limit=20, p=1.0),
        A.RGBShift(p=1.0),
        A.RandomGamma(p=1.0),
    ], p=0.5),
    _aug(A.CoarseDropout, 0.3,
         {"num_holes_range": (1, 6), "hole_height_range": (0.04, 0.12), "hole_width_range": (0.04, 0.12)},
         {"max_holes": 6, "max_height": 40, "max_width": 40, "min_holes": 1}),
]

train_tf = A.Compose(
    _base_aug
    + (_domain_gap_aug if CFG.IMPROVED else [])
    + [A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)), ToTensorV2()]
)

eval_tf = A.Compose([
    A.Resize(CFG.IMG_SIZE, CFG.IMG_SIZE),
    A.Normalize(mean=(0.485,0.456,0.406), std=(0.229,0.224,0.225)),
    ToTensorV2(),
])

class PolypDataset(Dataset):
    def __init__(self, pairs, transform, color_exchange_p=0.0):
        self.pairs = pairs
        self.transform = transform
        self.color_exchange_p = color_exchange_p
        self._lab_stats_cache = {}

    def __len__(self):
        return len(self.pairs)

    def _lab_stats(self, idx):
        if idx not in self._lab_stats_cache:
            lab = cv2.cvtColor(cv2.imread(self.pairs[idx][0]), cv2.COLOR_BGR2LAB).astype(np.float32).reshape(-1, 3)
            self._lab_stats_cache[idx] = (lab.mean(0), lab.std(0) + 1e-6)
        return self._lab_stats_cache[idx]

    def _color_exchange(self, img):
        # SANet-style colour exchange: give this image the colour statistics
        # (LAB mean/std) of another random training image, so the model learns
        # polyp SHAPE rather than the colour of one scanner.
        ref_mean, ref_std = self._lab_stats(random.randrange(len(self.pairs)))
        lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
        flat = lab.reshape(-1, 3)
        lab = (lab - flat.mean(0)) / (flat.std(0) + 1e-6) * ref_std + ref_mean
        return cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    def __getitem__(self, idx):
        img_path, mask_path = self.pairs[idx]
        img = cv2.cvtColor(cv2.imread(img_path), cv2.COLOR_BGR2RGB)
        if self.color_exchange_p > 0 and len(self.pairs) > 1 and random.random() < self.color_exchange_p:
            img = self._color_exchange(img)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        mask = (mask > 127).astype(np.float32)
        aug = self.transform(image=img, mask=mask)
        image = aug["image"]
        mask = aug["mask"].unsqueeze(0).float()
        return image, mask

# ============================================================
# 5. BUILD SPLITS  ->  STAGE 1 PUSH (manifest)
# ============================================================
kvasir_pairs   = load_kvasir_pairs(CFG.RAW_ROOT_KVASIR)
colondb_pairs  = load_colondb_pairs(CFG.RAW_ROOT_COLONDB)
etis_pairs     = load_etis_pairs(CFG.RAW_ROOT_ETIS)
clinicdb_pairs = load_clinicdb_pairs(CFG.RAW_ROOT_CLINICDB)

print(f"Kvasir-SEG pairs found  : {len(kvasir_pairs)}")
print(f"CVC-ColonDB pairs found : {len(colondb_pairs)}")
print(f"ETIS pairs found        : {len(etis_pairs)}")
print(f"CVC-ClinicDB pairs found: {len(clinicdb_pairs)}  (goes into TRAINING, not evaluated)")

assert len(kvasir_pairs) > 0, "No Kvasir-SEG pairs found — fix CFG.RAW_ROOT_KVASIR / folder names."
assert len(colondb_pairs) > 0, (
    "No CVC-ColonDB pairs found. Most likely cause: /kaggle/working is wiped on "
    "every session restart -- re-run the Hugging Face download cell (3b) in THIS "
    "session before running this cell, or fix CFG.RAW_ROOT_COLONDB."
)
assert len(etis_pairs) > 0, (
    "No ETIS pairs found. Most likely cause: /kaggle/working is wiped on every "
    "session restart -- re-run the Hugging Face download cell (3b) in THIS "
    "session before running this cell, or fix CFG.RAW_ROOT_ETIS."
)
assert len(clinicdb_pairs) > 0, (
    "No CVC-ClinicDB pairs found. Most likely cause: /kaggle/working is wiped on "
    "every session restart -- re-run the Hugging Face download cell (3b) in THIS "
    "session before running this cell, or fix CFG.RAW_ROOT_CLINICDB."
)

# ---- Smoke test: cap every pool to a handful of images for a fast full-pipeline run ----
if CFG.SMOKE_TEST:
    random.Random(42).shuffle(kvasir_pairs)
    random.Random(42).shuffle(colondb_pairs)
    random.Random(42).shuffle(etis_pairs)
    random.Random(42).shuffle(clinicdb_pairs)
    kvasir_pairs   = kvasir_pairs[:CFG.SMOKE_TEST_MAX_IMAGES]
    colondb_pairs  = colondb_pairs[:CFG.SMOKE_TEST_MAX_IMAGES]
    etis_pairs     = etis_pairs[:CFG.SMOKE_TEST_MAX_IMAGES]
    clinicdb_pairs = clinicdb_pairs[:CFG.SMOKE_TEST_MAX_IMAGES]
    print(f"[SMOKE TEST] Capped pools -> Kvasir={len(kvasir_pairs)}, "
          f"ColonDB={len(colondb_pairs)}, ETIS={len(etis_pairs)}, ClinicDB={len(clinicdb_pairs)}")

random.Random(42).shuffle(kvasir_pairs)
n_val = int(len(kvasir_pairs) * CFG.VAL_SPLIT)
kvasir_val   = kvasir_pairs[:n_val]
kvasir_train = kvasir_pairs[n_val:]

# Training pool = Kvasir train split + ALL of ClinicDB (never evaluated on).
# This is the standard PraNet-protocol training set composition, minus the
# 900-image Kvasir cap (we use whatever CFG.VAL_SPLIT leaves after holding
# out a validation slice), and is what should help ColonDB/ETIS generalize.
combined_train_pairs = kvasir_train + clinicdb_pairs

manifest_rows = []
for p, _ in kvasir_train:
    manifest_rows.append({"dataset": "kvasir", "split": "train", "path": p})
for p, _ in clinicdb_pairs:
    manifest_rows.append({"dataset": "clinicdb", "split": "train", "path": p})
for p, _ in kvasir_val:
    manifest_rows.append({"dataset": "kvasir", "split": "test", "path": p})
for p, _ in colondb_pairs:
    manifest_rows.append({"dataset": "colondb", "split": "test", "path": p})
for p, _ in etis_pairs:
    manifest_rows.append({"dataset": "etis", "split": "test", "path": p})

manifest_df = pd.DataFrame(manifest_rows)
# The split is fixed (random.Random(42) above), so every seed trains/tests on the same images.
stage_push(
    manifest_df, f"manifest_{CFG.RECIPE}.csv",
    kaggle_title="BAMSF-Net Polyp Seg — Data Manifest",
    message=f"stage1: manifest ({len(manifest_df)} rows)",
    tagged=False,
)

train_ds = PolypDataset(combined_train_pairs, train_tf,
                        color_exchange_p=CFG.COLOR_EXCHANGE_P if CFG.IMPROVED else 0.0)
val_ds   = PolypDataset(kvasir_val,   eval_tf)
colondb_ds = PolypDataset(colondb_pairs, eval_tf)
etis_ds    = PolypDataset(etis_pairs,    eval_tf)

train_loader = DataLoader(train_ds, batch_size=CFG.BATCH_SIZE, shuffle=True,
                           num_workers=CFG.NUM_WORKERS, pin_memory=True, drop_last=True)
val_loader   = DataLoader(val_ds, batch_size=CFG.BATCH_SIZE, shuffle=False, num_workers=CFG.NUM_WORKERS)
colondb_loader = DataLoader(colondb_ds, batch_size=CFG.BATCH_SIZE, shuffle=False, num_workers=CFG.NUM_WORKERS)
etis_loader    = DataLoader(etis_ds,    batch_size=CFG.BATCH_SIZE, shuffle=False, num_workers=CFG.NUM_WORKERS)

# ============================================================
# 9. TRAINING (one full run per seed)  ->  training log + checkpoint pushes
# ============================================================
def lr_lambda(epoch):
    if epoch < CFG.WARMUP_EPOCHS:
        return (epoch + 1) / CFG.WARMUP_EPOCHS
    progress = (epoch - CFG.WARMUP_EPOCHS) / max(1, CFG.EPOCHS - CFG.WARMUP_EPOCHS)
    return 0.5 * (1 + math.cos(math.pi * progress))

def train_one_seed(seed):
    set_run(seed)                      # seeds RNGs + sets tags/checkpoint name
    model = BAMSFNet().to(DEVICE)      # fresh weights for every seed

    if CFG.IMPROVED:
        # Pretrained encoder keeps the base LR; the randomly initialised decoder,
        # fusion blocks and edge head learn faster.
        enc_ids = {id(p) for p in model.encoder.parameters()}
        optimizer = torch.optim.AdamW([
            {"params": [p for p in model.parameters() if id(p) in enc_ids], "lr": CFG.LR},
            {"params": [p for p in model.parameters() if id(p) not in enc_ids], "lr": CFG.LR * CFG.DECODER_LR_MULT},
        ], weight_decay=CFG.WEIGHT_DECAY)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=CFG.LR, weight_decay=CFG.WEIGHT_DECAY)

    # EMA of the weights: a smoothed copy that is what we evaluate and save.
    ema = None
    if CFG.IMPROVED:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(CFG.EMA_DECAY), use_buffers=True)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = GradScaler()
    best_val_dice, log_rows = 0.0, []

    for epoch in range(CFG.EPOCHS):
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"[seed {seed}] Epoch {epoch+1}/{CFG.EPOCHS}")
        for imgs, masks in pbar:
            imgs, masks = imgs.to(DEVICE), masks.to(DEVICE)
            if CFG.IMPROVED:
                # Multi-scale training: each batch is trained at a random scale.
                s = random.choice(CFG.MS_TRAIN_SCALES)
                if s != 1.0:
                    size = int(round(CFG.IMG_SIZE * s / 32) * 32)
                    imgs = F.interpolate(imgs, size=(size, size), mode="bilinear", align_corners=False)
                    masks = (F.interpolate(masks, size=(size, size), mode="bilinear", align_corners=False) > 0.5).float()
            optimizer.zero_grad(set_to_none=True)
            with autocast():
                loss = total_loss(model(imgs), masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update_parameters(model)
            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        scheduler.step()
        eval_model = ema.module if ema is not None else model
        val_dice, val_iou = evaluate(eval_model, val_loader)
        log_rows.append({
            "epoch": epoch + 1, "train_loss": running_loss / len(train_loader),
            "val_dice_kvasir": val_dice, "val_iou_kvasir": val_iou,
            "lr": optimizer.param_groups[0]["lr"], "lr_decoder": optimizer.param_groups[-1]["lr"],
            "recipe": CFG.RECIPE, "seed": seed,
        })
        print(f"[seed {seed} | {epoch+1}] loss={log_rows[-1]['train_loss']:.4f}  "
              f"val_dice={val_dice:.4f}  val_iou={val_iou:.4f}")

        best_val_dice = max(best_val_dice, val_dice)   # logged only; never used to pick a checkpoint

        if (epoch + 1) % 20 == 0 or (epoch + 1) == CFG.EPOCHS:
            stage_push(pd.DataFrame(log_rows), "training_log.csv",
                       kaggle_title="BAMSF-Net Polyp Seg — Training Log",
                       message=f"stage2: training log through epoch {epoch+1}")

    # Save the FINAL weights (EMA when the improved recipe is on). No epoch is chosen
    # using the Kvasir test images, for any configuration, so ablations stay comparable.
    final_model = ema.module if ema is not None else model
    torch.save(final_model.state_dict(), os.path.join(CFG.CKPT_DIR, CFG.CKPT_NAME))
    ckpt_path = os.path.join(CFG.CKPT_DIR, CFG.CKPT_NAME)
    print(f"[seed {seed}] saved {CFG.CKPT_NAME}")
    if CFG.HF_REPO_ID:
        push_file_to_hf(ckpt_path, CFG.HF_REPO_ID, repo_type="model")

    del model, ema, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return ckpt_path

# ============================================================
# 10. EVALUATION OF ONE CHECKPOINT (TTA and no-TTA)
# ============================================================
def evaluate_one_seed(seed, ckpt_path):
    set_run(seed)
    model = BAMSFNet(pretrained=False).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    rows = []
    for name, loader, ds in [("Kvasir-SEG", val_loader, val_ds),
                             ("CVC-ColonDB", colondb_loader, colondb_ds),
                             ("ETIS-LaribPolypDB", etis_loader, etis_ds)]:
        dice, iou = evaluate(model, loader, use_tta=CFG.USE_TTA_FINAL_EVAL)
        dice_nt, iou_nt = evaluate(model, loader, use_tta=False)
        rows.append({"dataset": name, "dice": dice, "iou": iou, "n_images": len(ds),
                     "dice_no_tta": dice_nt, "iou_no_tta": iou_nt, "tta_gain": dice - dice_nt,
                     "recipe": CFG.RECIPE, "seed": seed})
    results_df = pd.DataFrame(rows)
    print(results_df.to_string(index=False))
    stage_push(results_df, "final_results.csv",
               kaggle_title="BAMSF-Net Polyp Seg — Final Results",
               message="stage3: final Dice/IoU on Kvasir/ColonDB/ETIS")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return results_df


# ---- reuse a checkpoint instead of retraining (BAMSF_REUSE_CKPT=1) ----------------------
def try_reuse_checkpoint(seed):
    """Return a local checkpoint path for CFG.RECIPE/seed if it exists locally or on Hugging Face, else None."""
    local = os.path.join(CFG.CKPT_DIR, CFG.CKPT_NAME)
    if os.path.exists(local):
        return local
    if CFG.HF_REPO_ID:
        try:
            from huggingface_hub import hf_hub_download
            return hf_hub_download(repo_id=CFG.HF_REPO_ID, filename=CFG.CKPT_NAME, token=HF_TOKEN, local_dir=CFG.CKPT_DIR)
        except Exception as e:
            print(f"no checkpoint {CFG.CKPT_NAME} on {CFG.HF_REPO_ID} ({type(e).__name__}); will train")
    return None


# make every top-level name (including _private helpers) available to `from ... import *`
__all__ = [_n for _n in dir() if not _n.startswith('__')]
