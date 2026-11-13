"""Tiny command-line helper: turns flags into the BAMSF_* environment variables that bamsfnet.core reads.
Call parse() BEFORE importing bamsfnet.core / bamsfnet.common."""
import argparse, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

def parse(description, extra=None):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--work", help="output root (data/checkpoints/results); default $BAMSF_WORK or /kaggle/working")
    p.add_argument("--kvasir", help="folder with Kvasir-SEG (images/, masks/)")
    p.add_argument("--smoke", action="store_true", help="tiny 2-epoch pipeline check")
    p.add_argument("--push", action="store_true", help="also push results to a Kaggle dataset")
    p.add_argument("--hf-repo", help="Hugging Face repo with the checkpoints, e.g. Sinthia00/bamsfnet-polyp-seg")
    if extra:
        extra(p)
    a = p.parse_args()
    if a.work: os.environ["BAMSF_WORK"] = a.work
    if a.kvasir: os.environ["BAMSF_KVASIR"] = a.kvasir
    if a.smoke: os.environ["BAMSF_SMOKE"] = "1"
    if a.push: os.environ["BAMSF_PUSH"] = "1"
    if a.hf_repo: os.environ["BAMSF_HF_REPO"] = a.hf_repo
    return a
