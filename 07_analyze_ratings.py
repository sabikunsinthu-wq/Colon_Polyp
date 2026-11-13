#!/usr/bin/env python
"""Analyse the filled rating sheet (paired Wilcoxon tests and preference counts). Needs <work>/results/task7/rating_sheet_FILLED.csv."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamsfnet.cli import parse

_a = parse(__doc__)
from bamsfnet.core import *
import numpy as np, pandas as pd
OUT = os.path.join(WORK, "results", "task7")

# ===== run AFTER the sheet has been filled in: upload the filled file as /kaggle/working/task7/rating_sheet_FILLED.csv =====
from scipy import stats
fp = f'{OUT}/rating_sheet_FILLED.csv'
if not os.path.exists(fp):
    print('No filled sheet yet. Skip this cell until the rater has returned it.')
else:
    S = pd.read_csv(fp).merge(pd.read_csv(f'{OUT}/rating_key_DO_NOT_SHARE.csv'), on='id')
    def pair(col):
        llm = np.where(S.A_is == 'LLM', S[f'A_{col}_1to5'], S[f'B_{col}_1to5']).astype(float)
        tpl = np.where(S.A_is == 'LLM', S[f'B_{col}_1to5'], S[f'A_{col}_1to5']).astype(float)
        d = llm - tpl
        try: p = stats.wilcoxon(llm, tpl).pvalue
        except Exception: p = float('nan')
        return {'criterion': col, 'LLM_mean': llm.mean().round(2), 'template_mean': tpl.mean().round(2), 'mean_diff': d.mean().round(2), 'wilcoxon_p': round(p, 3)}
    print(pd.DataFrame([pair(c) for c in ('accuracy', 'clarity', 'usefulness')]).to_string(index=False))
    pref = S.preferred_A_B_or_tie.str.strip().str.upper()
    won = np.where(pref == 'TIE', 'tie', np.where(((pref == 'A') & (S.A_is == 'LLM')) | ((pref == 'B') & (S.A_is != 'LLM')), 'LLM', 'template'))
    print('Preference:', pd.Series(won).value_counts().to_dict(), 'of', len(S))
