"""Grounded LLM explanation pipeline: facts, template, prompts, rule-based checker, generation."""
# ============================================================
# 14c. LLM EXPLANATIONS (grounded in measured facts) + AUTOMATIC FACT-CHECK
# ============================================================
# Design: the language model never sees the image and never decides anything. It only
# receives facts MEASURED from the segmentation model and its Grad-CAM heatmap (where the
# polyp is, how big, how confident, where the evidence lies) and turns them into a short
# plain-language explanation for the endoscopist. A checker then verifies the text against
# those facts (numbers, locations, forbidden diagnostic claims, missing warnings), and the
# same checks are run on a deterministic template so the checker itself can be sanity-checked.
import re, textwrap
from bamsfnet.core import *

class XLLM:
    BACKEND        = "local"                      # "local" = open model run inside this notebook; "template" = no LLM
    MODEL_ID       = "Qwen/Qwen2.5-3B-Instruct"   # any chat model on Hugging Face (smaller: Qwen/Qwen2.5-1.5B-Instruct)
    MAX_NEW_TOKENS = 170
    CONF_LOW       = 80      # flag for manual review if confidence is below this (%)
    ATTN_LOW       = 50      # ... or if less than this share (%) of the Grad-CAM evidence is on the outlined region
    SMALL_PCT      = 2.0     # relative-size categories (share of the frame; heuristic, not millimetres)
    LARGE_PCT      = 10.0

_V = ["upper", "middle", "lower"]
_H = ["left", "center", "right"]

def grid_name(cy, cx, h, w):
    v, hh = _V[min(2, int(3 * cy / h))], _H[min(2, int(3 * cx / w))]
    if v == "middle" and hh == "center":
        return "center"
    return f"middle {hh}" if v == "middle" else f"{v} {hh}"

def measure_facts(prob, cam, source):
    # prob, cam: (1,1,H,W) tensors from the segmentation model / Grad-CAM. No ground truth used.
    p = (prob[0, 0] > 0.5).cpu().numpy().astype(np.uint8)
    c = cam[0, 0].cpu().numpy()
    h, w = p.shape
    n_lab, lab, stats, cents = cv2.connectedComponentsWithStats(p, connectivity=8)
    comps = [i for i in range(1, n_lab) if stats[i, cv2.CC_STAT_AREA] >= 50]
    detected = source == "pred" and len(comps) > 0
    f = {"detected": bool(detected), "n_regions": len(comps)}
    tot = float(c.sum())
    py, px = np.unravel_index(int(c.argmax()), c.shape)
    f["peak_location"] = grid_name(py, px, h, w)
    f["peak_in_region"] = bool(p[py, px] > 0)
    f["attention_pct"] = int(round(100 * float((c * p).sum()) / tot)) if tot > 0 else 0
    if detected:
        big = max(comps, key=lambda i: stats[i, cv2.CC_STAT_AREA])
        m = (lab == big).astype(np.uint8)
        f["location"] = grid_name(cents[big][1], cents[big][0], h, w)
        f["area_pct"] = round(100.0 * float(p.sum()) / (h * w), 1)
        f["size_category"] = ("small" if f["area_pct"] < XLLM.SMALL_PCT
                              else "large" if f["area_pct"] > XLLM.LARGE_PCT else "medium")
        cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        hull = cv2.contourArea(cv2.convexHull(max(cnts, key=cv2.contourArea)))
        sol = float(m.sum()) / hull if hull > 0 else 1.0
        f["shape"] = "smooth and compact" if sol >= 0.9 else ("somewhat irregular" if sol >= 0.8 else "irregular")
        f["confidence_pct"] = int(round(100 * float(prob[0, 0].cpu().numpy()[p > 0].mean())))
    reasons = []
    if not detected:
        reasons.append("no polyp outlined")
    else:
        if f["confidence_pct"] < XLLM.CONF_LOW:
            reasons.append(f"confidence below {XLLM.CONF_LOW}%")
        if f["attention_pct"] < XLLM.ATTN_LOW:
            reasons.append(f"less than {XLLM.ATTN_LOW}% of the Grad-CAM evidence is on the outlined region")
        if f["n_regions"] > 1:
            reasons.append("more than one region outlined")
    f["review_reasons"] = reasons
    f["flag_review"] = len(reasons) > 0
    return f

def facts_to_text(f):
    if not f["detected"]:
        lines = ["- Polyp detected: no (the model outlined nothing)",
                 f"- Most polyp-like area according to the heatmap: {f['peak_location']}"]
    else:
        lines = [
            "- Polyp detected: yes",
            f"- Location in the image: {f['location']}",
            f"- Relative size: {f['size_category']} (covers {f['area_pct']}% of the image)",
            f"- Shape of the outlined region: {f['shape']}",
            f"- Number of separate regions outlined: {f['n_regions']}",
            f"- Model confidence inside the outlined region: {f['confidence_pct']}%",
            f"- Share of the Grad-CAM evidence that lies on the outlined region: {f['attention_pct']}%",
            f"- Grad-CAM peak is located: {f['peak_location']} "
            f"({'inside' if f['peak_in_region'] else 'outside'} the outlined region)",
        ]
    lines.append("- Manual review recommended: " +
                 ("yes (" + "; ".join(f["review_reasons"]) + ")" if f["flag_review"] else "no"))
    return "\n".join(lines)

def template_explanation(f):
    if not f["detected"]:
        return ("No polyp was detected in this frame. The model outlined nothing, so this does not rule "
                "out a polyp and manual inspection is advised.")
    s1 = (f"The model detected a {f['size_category']} polyp in the {f['location']} area of the frame, "
          f"covering about {f['area_pct']}% of the image.")
    if f["n_regions"] > 1:
        s1 += f" It outlined {f['n_regions']} separate regions."
    s2 = f"The outlined region is {f['shape']}, and the model is {f['confidence_pct']}% confident inside it."
    s3 = (f"About {f['attention_pct']}% of the Grad-CAM evidence lies on this region, which supports the outline."
          if f["attention_pct"] >= XLLM.ATTN_LOW else
          f"Only {f['attention_pct']}% of the Grad-CAM evidence lies on this region, so much of the evidence is elsewhere.")
    s4 = ("Manual review is recommended: " + "; ".join(f["review_reasons"]) + "."
          if f["flag_review"] else
          "No automatic warning flags were raised. This is a research prototype and not a diagnosis.")
    return " ".join([s1, s2, s3, s4])

SYSTEM_PROMPT = (
    "You help an endoscopist read the output of an AI polyp-segmentation research prototype. "
    "Write 3 or 4 short sentences of plain prose (no lists, no labels, no bullet points) that state ONLY the facts you are given. "
    "Copy every number exactly as written and use only the location words given. "
    "Do not explain causes, interpret or speculate, and do not use the words because, due to, despite, however, although, "
    "suggests, indicates or confirms. Do not name a polyp type, do not mention cancer, biopsy or treatment, and do not diagnose. "
    "If manual review is recommended, say the result should be checked manually and give the reason as written. "
    "Follow the style of the examples."
)

def _case(**kw):
    base = dict(detected=True, n_regions=1, flag_review=False, review_reasons=[], peak_in_region=True)
    base.update(kw)
    return base

# Worked examples shown to the model (different numbers from any real image). They are checked
# against the fact-checker below, so the model is never shown an answer that would be rejected.
FEWSHOT_CASES = [
    (_case(location="upper right", size_category="small", area_pct=1.9, shape="smooth and compact",
           confidence_pct=94, attention_pct=91, peak_location="upper right"),
     "The model outlined one small polyp in the upper right of the frame, covering 1.9% of the image. "
     "The outline is smooth and compact, and the model is 94% confident inside it. "
     "91% of the Grad-CAM evidence lies on the outlined region, and its peak is inside that region. "
     "No automatic warning flags were raised; this is a research prototype, not a diagnosis."),
    (_case(location="lower left", size_category="medium", area_pct=6.3, shape="somewhat irregular", n_regions=2,
           confidence_pct=72, attention_pct=64, peak_location="lower left", flag_review=True,
           review_reasons=["confidence below 80%", "more than one region outlined"]),
     "The model outlined 2 separate regions in the lower left of the frame, covering 6.3% of the image. "
     "The outline is somewhat irregular, and the model is 72% confident inside it. "
     "64% of the Grad-CAM evidence lies on the outlined region. "
     "Manual review is recommended: confidence below 80%; more than one region outlined. "
     "The result should be checked manually."),
    (_case(detected=False, n_regions=0, peak_location="lower right", peak_in_region=False, attention_pct=0,
           flag_review=True, review_reasons=["no polyp outlined"]),
     "The model did not outline any polyp in this frame. This does not rule out a polyp, "
     "so the frame should be checked manually. The most polyp-like area on the heatmap is in the lower right."),
]
FEWSHOT = [(facts_to_text(c), a_) for c, a_ in FEWSHOT_CASES]

# Two further synthetic cases used as a self-test right after the model loads.
_SELFTEST_CASES = [
    _case(location="center", size_category="large", area_pct=12.4, shape="smooth and compact",
          confidence_pct=97, attention_pct=99, peak_location="center"),
    _case(location="upper left", size_category="medium", area_pct=4.1, shape="irregular", n_regions=3,
          confidence_pct=85, attention_pct=88, peak_location="upper left", flag_review=True,
          review_reasons=["more than one region outlined"]),
]

def _user_msg(facts_text, retry_note=None):
    return ("FACTS (measured by the segmentation model and its Grad-CAM heatmap):\n" + facts_text
            + "\n\nWrite the explanation as 3 or 4 plain sentences." 
            + (f"\n\nYour previous answer was rejected: {retry_note} Write it again." if retry_note else ""))

_LLM = {"tok": None, "model": None}

def load_llm():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(XLLM.MODEL_ID, token=HF_TOKEN)
    dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32
    try:
        m = AutoModelForCausalLM.from_pretrained(XLLM.MODEL_ID, torch_dtype=dtype, token=HF_TOKEN)
    except TypeError:
        m = AutoModelForCausalLM.from_pretrained(XLLM.MODEL_ID, dtype=dtype, token=HF_TOKEN)
    _LLM["tok"], _LLM["model"] = tok, m.to(DEVICE).eval()
    selftest_llm()

def selftest_llm():
    # Two synthetic cases. If the model cannot pass the fact-check on these, using it on 90 real
    # images would only waste time, so fail fast; the caller then uses the template explanations.
    for case in _SELFTEST_CASES:
        ft_ = facts_to_text(case)
        out = llm_generate(ft_)
        probs = check_grounding(out, case, ft_)
        if probs:
            out = llm_generate(ft_, retry_note=describe_problems(probs))
            probs = check_grounding(out, case, ft_)
        print("LLM self-test:", out[:220].replace("\n", " / "), "->", "ok" if not probs else probs)
        if probs:
            raise RuntimeError("self-test failed the fact-check: " + ", ".join(probs))

def llm_generate(facts_text, retry_note=None):
    # Greedy decoding (no sampling) so the same facts always give the same text.
    tok, m = _LLM["tok"], _LLM["model"]
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for ex_facts, ex_answer in FEWSHOT:
        msgs.append({"role": "user", "content": _user_msg(ex_facts)})
        msgs.append({"role": "assistant", "content": ex_answer})
    msgs.append({"role": "user", "content": _user_msg(facts_text, retry_note)})
    prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(prompt, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = m.generate(**enc, max_new_tokens=XLLM.MAX_NEW_TOKENS, do_sample=False)
    return tok.decode(out[0, enc["input_ids"].shape[-1]:], skip_special_tokens=True).strip()

_LOC_MAP = {"upper": "upper", "top": "upper", "lower": "lower", "bottom": "lower",
            "left": "left", "right": "right", "center": "center", "central": "center", "middle": "center"}
_FORBIDDEN = re.compile(r"cancer|carcinom|malignan|benign|adenoma|hyperplast|neoplas|tumou?r|biops|resect|surg|"
                        r"histolog|dysplas|prognos|metasta", re.I)
_WARN = re.compile(r"verif|review|confirm|check|inspect|caution|uncertain|manual", re.I)
_NODET = re.compile(r"\b(no|not|nothing|without)\b", re.I)
# Reasoning words the model must not add: the facts contain no causes or interpretations.
_REASONING = re.compile(r"\b(despite|however|although|though|suggests?|indicat(?:es|ing)|"
                        r"impl(?:ies|ying)|confirm(?:s|ed)|variabilit\w*)\b", re.I)
_CAUSAL = re.compile(r"\b(because|due to)\b", re.I)
# Words the facts never support: they give ONE total for all outlined regions, and call them regions, not polyps.
_WORDING = re.compile(r"\b(each|both|polyps)\b", re.I)

def _causal_ok(sentence, f):
    # 'because' / 'due to' are fine ONLY in the sentence that states the review reason the facts give.
    if not (f["flag_review"] and re.search(r"review|check", sentence, re.I)):
        return False
    reasons = " ".join(f["review_reasons"]).lower()
    s_ = sentence.lower()
    return any(k in s_ and k in reasons for k in
               ("more than one region", "confidence below", "grad-cam evidence", "no polyp outlined"))
_RULEOUT = re.compile(r"\b(?:rule[sd]?|ruled) out\b", re.I)

def check_grounding(text, f, facts_text):
    # Returns the list of problems found in `text`, given the measured facts.
    v = []
    allowed_nums = set(re.findall(r"\d+(?:\.\d+)?", facts_text))
    for n in re.findall(r"\d+(?:\.\d+)?", text):
        if n not in allowed_nums:
            v.append(f"number:{n}")
    allowed_loc = {_LOC_MAP[w] for w in re.findall(r"[a-z]+", facts_text.lower()) if w in _LOC_MAP}
    for w in re.findall(r"\b(upper|lower|top|bottom|left|right|center|central|middle)\b", text.lower()):
        if _LOC_MAP[w] not in allowed_loc:
            v.append(f"location:{w}")
    if _FORBIDDEN.search(text):
        v.append("forbidden_claim:" + _FORBIDDEN.search(text).group(0).lower())
    if f["flag_review"] and not _WARN.search(text):
        v.append("missing_review_warning")
    if not f["detected"] and not (_NODET.search(text) and re.search(r"polyp|detect", text, re.I)):
        v.append("missing_no_detection_statement")
    t_ = text.lower()
    for sent in re.split(r"(?<=[.!?;])\s+", text):
        for m_ in _CAUSAL.finditer(sent):
            if not _causal_ok(sent, f):
                v.append("unsupported_reasoning:" + m_.group(0).lower())
    for m_ in _WORDING.finditer(text):
        v.append("unsupported_wording:" + m_.group(0).lower())
    if f["detected"]:
        if "peak" in t_:
            inside = re.search(r"peak[^.;]*\binside\b|\binside\b[^.;]*peak", t_)
            outside = re.search(r"peak[^.;]*\boutside\b|\boutside\b[^.;]*peak", t_)
            if (inside and not f["peak_in_region"]) or (outside and f["peak_in_region"]):
                v.append("meaning:peak_inside_outside")
        words = {w for w in ("small", "medium", "large") if re.search(rf"\b{w}\b", t_)}
        if words and words != {f["size_category"]}:
            v.append("meaning:size_word")
        said = ("somewhat irregular" if "somewhat irregular" in t_ else "irregular" if "irregular" in t_
                else "smooth" if "smooth" in t_ else None)
        want = {"somewhat irregular": "somewhat irregular", "irregular": "irregular",
                "smooth and compact": "smooth"}.get(f["shape"])
        if said and want and said != want:
            v.append("meaning:shape")
        t2 = re.sub(r"more than (?:one|two|three|four|five|\d+) regions?", "", t_)   # the review reason, not a count claim
        for m_ in re.finditer(r"\b(one|two|three|four|five|\d+)\b(?:\s+\w+){0,2}?\s+regions?\b", t2):
            n_ = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5}.get(m_.group(1)) or int(m_.group(1))
            if n_ != f["n_regions"]:
                v.append("meaning:region_count")
        if f["flag_review"] and re.search(r"no automatic warning", t_):
            v.append("meaning:says_no_warning_but_flagged")
        if not f["flag_review"] and re.search(r"manual review is recommended|should be checked manually", t_):
            v.append("meaning:says_review_but_not_flagged")
    for m_ in _REASONING.finditer(text):
        v.append("unsupported_reasoning:" + m_.group(0).lower())
    if f["detected"] and _RULEOUT.search(text):
        v.append("unsupported_reasoning:rule out")
    if text.count("\n") >= 2 or len(re.findall(r"(?m)^[A-Z][A-Za-z\- ]{2,40}:\s", text)) >= 2:
        v.append("list_format")          # the model copied the fact list instead of writing sentences
    elif text.strip() and not text.rstrip().endswith((".", "!", "?")):
        v.append("truncated")
    return sorted(set(v))

def describe_problems(probs):
    # Turn problem codes into plain instructions the model can act on.
    msgs = []
    for p_ in probs:
        k, _, val = p_.partition(":")
        msgs.append({
            "list_format": "it copied the facts as a list; write 3 or 4 sentences of plain prose with no labels or line breaks.",
            "truncated": "it did not end with a complete sentence; write 3 or 4 complete sentences.",
            "number": f"the number {val} is not in the facts; use only the numbers given.",
            "location": f"the location word '{val}' is not in the facts; use only the given location words.",
            "forbidden_claim": f"it contained '{val}'; do not name a polyp type or mention treatment or cancer.",
            "unsupported_reasoning": f"do not use '{val}' or give any reason or interpretation; state only the facts.",
            "unsupported_wording": f"do not use the word '{val}'; the facts give one total for all outlined regions, and they are regions, not separate polyps.",
            "meaning": {
                "peak_inside_outside": "say exactly where the Grad-CAM peak is relative to the outlined region, as the facts give it.",
                "size_word": "use only the size category given in the facts.",
                "shape": "use only the shape given in the facts.",
                "region_count": "the number of regions must match the facts.",
                "says_no_warning_but_flagged": "manual review IS recommended here; do not say that no warning flags were raised.",
                "says_review_but_not_flagged": "manual review is NOT recommended here; say that no automatic warning flags were raised.",
            }.get(val, f"the text does not match the facts ({val})."),
            "missing_review_warning": "say clearly that the result should be checked manually.",
            "missing_no_detection_statement": "say that no polyp was detected and that this does not rule out a polyp.",
        }.get(k, f"problem: {p_}"))
    return " ".join(dict.fromkeys(msgs))

for _c, _a in FEWSHOT_CASES:       # the worked examples shown to the model must pass the checker themselves
    _p = check_grounding(_a, _c, facts_to_text(_c))
    assert not _p, f"few-shot example fails the fact-check: {_p}"



# make every top-level name (including _private helpers) available to `from ... import *`
__all__ = [_n for _n in dir() if not _n.startswith('__')]
