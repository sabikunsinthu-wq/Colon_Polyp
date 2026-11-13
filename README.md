# BAMSF-Net: explainable colon polyp segmentation

Code for the paper *Explainable Colon Polyp Segmentation with Quantitatively Verified Grad-CAM and Fact-Checked Language-Model Explanations* (Sabikun Nahar Sinthia, Department of Software Engineering, Daffodil International University, Dhaka, Bangladesh).

The study trains BAMSF-Net (PVTv2-B2 encoder, channel-spatial attention fusion decoder, boundary head) with three seeds, tests the accuracy claim against published values with a decision rule fixed in advance, audits Grad-CAM with deletion/insertion tests, and checks language-model explanations with a rule-based fact checker.

## Layout

```
bamsfnet/
  core.py          configuration, model (BAMSF-Net), losses, metrics, optional push helpers
  common.py        data loading, splits, training and evaluation functions
  llm_pipeline.py  grounded LLM explanations: facts, template, prompts, rule-based checker
  cli.py           command-line flags -> BAMSF_* environment variables
scripts/
  01_train_eval.py        train + evaluate one configuration (full | no_edge | no_csaf | no_tricks), benchmark claim, ablation table
  02_explain_multiseed.py Grad-CAM faithfulness audit over 3 seeds
  03_explain_llm.py       seed-0 audit, LLM explanations (Qwen2.5-3B-Instruct) with fact-check
  04_validation.py        extra metrics (S/E/wF/MAE), model-randomization check, robust AUC summaries
  05_heldout_cvc300.py    one-time evaluation on CVC-300 (never used in design)
  06_llm_comparison.py    constrained LLM vs plain LLM vs template; blinded rating sheet
  07_analyze_ratings.py   analyse a filled rating sheet
tools/make_results_zip.py zip all result files into one archive
notebooks/run_all.ipynb   runs the scripts by command and zips the results (Kaggle)
```

## Run everything on Kaggle

Step-by-step instructions are in [INSTRUCTIONS.md](INSTRUCTIONS.md). In short: Open `notebooks/run_all.ipynb`, set the accelerator to a GPU and Internet to On, add the Kvasir-SEG dataset as input and the secrets `HF_TOKEN` (and `GITHUB_TOKEN` while the repo is private), edit the Settings cell, and Run All. The last cell writes `bamsfnet_results.zip` to `/kaggle/working`.

## Run from the command line

```bash
pip install -r requirements.txt
python scripts/01_train_eval.py --ablation full --seeds 0,1,2 --work out --kvasir /path/to/Kvasir-SEG --hf-repo Sinthia00/bamsfnet-polyp-seg --reuse-ckpt
python scripts/02_explain_multiseed.py --work out --kvasir /path/to/Kvasir-SEG --hf-repo Sinthia00/bamsfnet-polyp-seg
python tools/make_results_zip.py --work out
```

`--reuse-ckpt` evaluates existing checkpoints (local or on Hugging Face) instead of training; leave it out to train. `--smoke` runs a two-epoch pipeline check on a few images. Results are written to `<work>/results/kaggle_push/` (the folder name is historical); `--push` additionally publishes them to a Kaggle dataset.

## Data

- Kvasir-SEG: provide as a folder with `images/` and `masks/`. A random 12% (120 images, fixed seed 42) is the test split; the rest is used for training.
- CVC-ClinicDB (training), CVC-ColonDB and ETIS-LaribPolypDB (held-out tests): downloaded automatically from the Hugging Face mirror `saadwazir/MedCAGD-Dataset-Collection`.
- CVC-300: downloaded from `Zyna1121/lightpranet-polyp-data` (the standard PraNet TestDataset) by `05_heldout_cvc300.py`.

## Reproducibility notes

- The numbers in the paper come from the original notebook runs. GPU kernels are not bit-wise deterministic, so a fresh retraining gives close but not identical values.
- Published baseline values used in the comparison are those listed in `scripts/01_train_eval.py` (`LITERATURE`); see the paper for sources and caveats.
- The blinded rating sheet from `06_llm_comparison.py` is written once. If it already exists, new files get a `_NEW` suffix so a sheet already given to a rater is not overwritten.

## License

See `LICENSE`.
