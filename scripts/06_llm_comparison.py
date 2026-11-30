#!/usr/bin/env python
"""Constrained LLM vs plain (unconstrained) LLM vs template on the same fact lists, checked by the same rule-based checker;
also writes the blinded rating sheet (template vs LLM) for a human rater."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bamsfnet.cli import parse

_cli_args = parse(__doc__, lambda p: p.add_argument("--csv", help="llm_explanations_improved_seed0.csv (default: output of 03_explain_llm.py)"))
from bamsfnet.core import *
from bamsfnet.llm_pipeline import *
import glob, json, re, textwrap
OUT = os.path.join(WORK, "results", "task7"); os.makedirs(OUT, exist_ok=True)
_default = os.path.join(CFG.RESULTS_DIR, "kaggle_push", "llm_explanations_improved_seed0.csv")
_csv = _cli_args.csv or _default
assert os.path.exists(_csv), f"{_csv} not found - run scripts/03_explain_llm.py first or pass --csv"
SRC = pd.read_csv(_csv).fillna("")
print(len(SRC), "rows;", SRC.dataset.value_counts().to_dict(), "| device:", DEVICE)

# ===== rebuild the fact dicts from the saved fact text, and verify the round trip =====
def parse_facts(ft):
    L = [l.strip() for l in ft.replace(' | ', '\n').split('\n') if l.strip()]
    d = {}
    for l in L:
        k, _, v = l[2:].partition(': ')
        d[k] = v
    det = d['Polyp detected'].startswith('yes')
    f = {'detected': det, 'n_regions': 0, 'review_reasons': []}
    rv = d['Manual review recommended']
    f['flag_review'] = rv.startswith('yes')
    if f['flag_review']:
        f['review_reasons'] = [r.strip() for r in rv[rv.index('(')+1:rv.rindex(')')].split(';')]
    if det:
        f['location'] = d['Location in the image']
        m = re.match(r'(\w+) \(covers ([\d.]+)%', d['Relative size'])
        f['size_category'], f['area_pct'] = m.group(1), float(m.group(2))
        f['shape'] = d['Shape of the outlined region']
        f['n_regions'] = int(d['Number of separate regions outlined'])
        f['confidence_pct'] = int(d['Model confidence inside the outlined region'].rstrip('%'))
        f['attention_pct'] = int(d['Share of the Grad-CAM evidence that lies on the outlined region'].rstrip('%'))
        m = re.match(r'([\w ]+) \((inside|outside)', d['Grad-CAM peak is located'])
        f['peak_location'], f['peak_in_region'] = m.group(1), m.group(2) == 'inside'
    else:
        f['peak_location'] = d['Most polyp-like area according to the heatmap']
        f['peak_in_region'] = False; f['attention_pct'] = 0
    return f

bad = 0
for _, r in SRC.iterrows():
    f = parse_facts(r['facts'])
    ft = facts_to_text(f)
    if ft.replace('\n', ' | ') != r['facts']:
        bad += 1
print('fact round-trip mismatches:', bad, 'of', len(SRC))
assert bad == 0, 'fact parser does not reproduce the saved facts'
for case in [c_ for c_, _ in FEWSHOT_CASES] + _SELFTEST_CASES:      # parser also reproduces the synthetic cases
    assert facts_to_text(parse_facts(facts_to_text(case))) == facts_to_text(case)
# ===== run: constrained pipeline (reproduction), plain unconstrained LLM, template =====
print('Loading', XLLM.MODEL_ID)
load_llm()

PLAIN_SYSTEM = ("You help an endoscopist read the output of an AI polyp-segmentation research prototype. "
                "Explain the result below to the endoscopist in a short paragraph.")
def plain_generate(ft):
    tok, m = _LLM['tok'], _LLM['model']
    msgs = [{'role': 'system', 'content': PLAIN_SYSTEM},
            {'role': 'user', 'content': 'FACTS (measured by the segmentation model and its Grad-CAM heatmap):\n' + ft}]
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors='pt').to(DEVICE)
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=XLLM.MAX_NEW_TOKENS, do_sample=False)
    return tok.decode(out[0, enc['input_ids'].shape[-1]:], skip_special_tokens=True).strip()

rows = []
for _, r in SRC.iterrows():
    f = parse_facts(r['facts']); ft = facts_to_text(f)
    tmpl = template_explanation(f)
    first = llm_generate(ft); p1 = check_grounding(first, f, ft)
    fin, p2 = first, p1
    if p1:
        fin = llm_generate(ft, retry_note=describe_problems(p1)); p2 = check_grounding(fin, f, ft)
    plain = plain_generate(ft); p3 = check_grounding(plain, f, ft)
    rows.append({'dataset': r['dataset'], 'idx': r['idx'], 'facts': r['facts'], 'flag_review': f['flag_review'],
                 'template': tmpl, 'p_template': ';'.join(check_grounding(tmpl, f, ft)),
                 'constr_first': first, 'p_first': ';'.join(p1),
                 'constr_final': fin, 'p_final': ';'.join(p2),
                 'plain': plain, 'p_plain': ';'.join(p3),
                 'saved_first_matches': (first == r['llm_first_text']) if r['llm_first_text'] else None})
R = pd.DataFrame(rows)
R.to_csv(f'{OUT}/task7_all_texts.csv', index=False)

FACTUAL = ('number', 'location', 'forbidden_claim', 'meaning', 'missing_review_warning', 'missing_no_detection_statement')
def kinds(s): return [x.split(':')[0] for x in s.split(';') if x]
def summarize(col, name):
    n = len(R); ok = (R[col] == '').sum()
    fact = sum(any(k in FACTUAL for k in kinds(s)) for s in R[col])
    style = sum(any(k not in FACTUAL for k in kinds(s)) for s in R[col])
    return {'source': name, 'n': n, 'no_problem_pct': round(100*ok/n, 1), 'n_with_factual_error': fact,
            'factual_error_pct': round(100*fact/n, 1), 'n_with_style_or_reasoning_violation': style}
T = pd.DataFrame([summarize('p_template', 'template'),
                  summarize('p_first', 'constrained LLM, first try'),
                  summarize('p_final', 'constrained LLM, after one retry'),
                  summarize('p_plain', 'plain unconstrained LLM')])
print('\nSame 90 fact lists, same checker:\n'); print(T.to_string(index=False))
print('\nProblem types, plain unconstrained LLM:')
from collections import Counter
print(Counter(k for s in R.p_plain for k in set(kinds(s))).most_common())
print('\nProblem types, constrained LLM first try:')
print(Counter(k for s in R.p_first for k in set(kinds(s))).most_common())
m = R.saved_first_matches.dropna()
print('\nReproduction: first-try text identical to the saved CSV for', int(m.sum()), 'of', len(m), 'rows')
print('Mean words: template %.1f | constrained %.1f | plain %.1f' % tuple(R[c].str.split().str.len().mean() for c in ('template','constr_final','plain')))
T.to_csv(f'{OUT}/task7_comparison.csv', index=False)
print('\nExample plain-LLM texts with a factual error:')
for _, r in R[[any(k in FACTUAL for k in kinds(s)) for s in R.p_plain]].head(3).iterrows():
    print('FACTS:', r.facts); print('PLAIN:', r.plain); print('PROBLEMS:', r.p_plain, '\n')
# ===== blinded rating sheet: template vs constrained LLM (rows where the LLM text passed the check) =====
rng = np.random.RandomState(0)
pool = R[R.p_final == '']
pick = pd.concat([g.sample(min(10, len(g)), random_state=0) for _, g in pool.groupby('dataset')]).reset_index(drop=True)
sheet, key = [], []
for i, r in pick.iterrows():
    llm_is_A = bool(rng.rand() < 0.5)
    A, B = (r.constr_final, r.template) if llm_is_A else (r.template, r.constr_final)
    sheet.append({'id': i+1, 'dataset': r.dataset, 'image_idx': r.idx, 'facts': r.facts, 'text_A': A, 'text_B': B,
                  'A_accuracy_1to5': '', 'B_accuracy_1to5': '', 'A_clarity_1to5': '', 'B_clarity_1to5': '',
                  'A_usefulness_1to5': '', 'B_usefulness_1to5': '', 'preferred_A_B_or_tie': '', 'comments': ''})
    key.append({'id': i+1, 'A_is': 'LLM' if llm_is_A else 'template'})
_sfx = '' if not os.path.exists(f'{OUT}/rating_sheet_BLINDED.csv') else '_NEW'   # never overwrite a sheet that may already be with a rater
if _sfx:
    print('rating_sheet_BLINDED.csv already exists: writing *_NEW files instead; keep using the old sheet together with the OLD key.')
pd.DataFrame(sheet).to_csv(f'{OUT}/rating_sheet_BLINDED{_sfx}.csv', index=False)
pd.DataFrame(key).to_csv(f'{OUT}/rating_key_DO_NOT_SHARE{_sfx}.csv', index=False)
print(len(sheet), 'rows written to', OUT)
print('Give ONLY rating_sheet_BLINDED.csv to the rater. Keep the key file.')
