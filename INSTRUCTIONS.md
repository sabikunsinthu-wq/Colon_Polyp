# How to run the whole study on Kaggle

The notebook `notebooks/run_all.ipynb` downloads this repository, runs every stage by command and zips all results into one archive.

## What you set up on Kaggle (about 5 minutes)

1. Upload `notebooks/run_all.ipynb` as a new Kaggle notebook (File -> Import notebook).
2. In the notebook's settings, set the accelerator to **GPU T4** and **Internet: On**.
3. Add Input: your **Kvasir-SEG** dataset (the same one used before, with `images/` and `masks/`). If its path differs from the default, edit `KVASIR` in the Settings cell.
4. Add-ons -> Secrets: add `HF_TOKEN`, and add `GITHUB_TOKEN` because the repository is private. For `GITHUB_TOKEN`, create a GitHub personal access token that can read this repository (GitHub -> Settings -> Developer settings -> Personal access tokens). If you make the repository public, the GitHub token is not needed.
5. **Run All.** The result is `bamsfnet_results.zip` in the Output panel (`/kaggle/working`), ready to download.

## Notes

- Keep `REUSE_CKPT = True` in the Settings cell. This evaluates the trained checkpoints on Hugging Face (`Sinthia00/bamsfnet-polyp-seg`) and does not retrain, so it fits in one Kaggle session. Retraining all four configurations (full model and three ablations, three seeds each) takes about 14 hours of GPU time and does not fit in one session; if you want it, switch on one training stage per session.
- The zip does not contain checkpoints (they are on Hugging Face). It does contain every CSV table, the figures and the blinded rating sheet with its key. Give a rater only `results/task7/rating_sheet_BLINDED.csv`, never the key.
- Individual stages can also be run from the command line, see `README.md`.
- If a stage fails (a download or a missing package, for example), the error is shown in the notebook output; fix it and run the failed cell again, because finished results are kept.
