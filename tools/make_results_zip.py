#!/usr/bin/env python
"""Zip every result file (CSV tables, figures, rating sheets) into one archive you can download.

Usage: python tools/make_results_zip.py [--work /kaggle/working] [--out bamsfnet_results.zip] [--with-checkpoints]
Checkpoints (*.pth, ~100 MB each) are left out unless --with-checkpoints is given; they are on Hugging Face.
"""
import argparse, datetime, os, platform, sys, zipfile

p = argparse.ArgumentParser()
p.add_argument("--work", default=os.environ.get("BAMSF_WORK", "/kaggle/working"))
p.add_argument("--out", default=None)
p.add_argument("--with-checkpoints", action="store_true")
a = p.parse_args()
out = a.out or os.path.join(a.work, "bamsfnet_results.zip")

roots = [os.path.join(a.work, "results")]
if a.with_checkpoints:
    roots.append(os.path.join(a.work, "checkpoints"))

def info():
    lines = [f"created: {datetime.datetime.now().isoformat(timespec='seconds')}",
             f"python: {platform.python_version()} on {platform.platform()}"]
    try:
        import torch
        lines.append(f"torch: {torch.__version__} | cuda: {torch.cuda.is_available()}"
                     + (f" | gpu: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else ""))
    except Exception:
        pass
    for m in ("timm", "albumentations", "transformers", "pandas", "scipy"):
        try:
            lines.append(f"{m}: {__import__(m).__version__}")
        except Exception:
            pass
    return "\n".join(lines)

n = 0
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for root in roots:
        for dp, _, files in os.walk(root):
            for f in sorted(files):
                if f == "dataset-metadata.json" or f.endswith(".zip"):
                    continue
                path = os.path.join(dp, f)
                z.write(path, os.path.relpath(path, a.work))
                n += 1
    z.writestr("RUN_INFO.txt", info() + "\n")
print(f"wrote {out}: {n} files, {os.path.getsize(out) / 1e6:.1f} MB")
