"""Score predicted tickets against gold labels.

Metrics:
- json_valid: the output parses as a JSON object with the schema's keys
- per-field accuracy for every scalar field (after light normalisation: case, spaces, hyphens,
  phone formats)
- issues: micro precision / recall / F1 over issue labels, and exact-set accuracy
- exact_match: every field of the ticket is correct
A prediction that is not valid JSON counts as wrong on every field.

Usage: python src/evaluate.py data/test.jsonl predictions.jsonl
       (predictions.jsonl: one {"pred": "<raw model output>"} per line, same order as the data)
"""
import json
import re
import sys
from collections import defaultdict

from schema import KEYS

SCALARS = [k for k in KEYS if k != "issues"]


def parse(raw: str):
    """First JSON object in the text, or None."""
    if not isinstance(raw, str):
        return raw if isinstance(raw, dict) else None
    m = re.search(r"\{.*\}", raw, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def norm(key, v):
    if v is None or v == "" or v == []:
        return None
    if key == "budget_pkr":
        try:
            return int(float(str(v).replace(",", "")))
        except ValueError:
            return str(v)
    if key == "phone":
        d = re.sub(r"\D", "", str(v))
        if d.startswith("92"):
            d = "0" + d[2:]
        return d
    return re.sub(r"[\s\-_.,]", "", str(v)).casefold()


def score(golds, preds, langs=None):
    n = len(golds)
    valid = 0
    correct = defaultdict(int)
    tp = fp = fn = 0
    issues_exact = exact = 0
    by_lang = defaultdict(lambda: [0, 0])
    for i, (g, raw) in enumerate(zip(golds, preds)):
        p = parse(raw)
        ok_all = False
        if p is not None and all(k in p for k in KEYS):
            valid += 1
            ok_all = True
            for k in SCALARS:
                if norm(k, p.get(k)) == norm(k, g[k]):
                    correct[k] += 1
                else:
                    ok_all = False
            ps = set(p.get("issues") or []) if isinstance(p.get("issues"), list) else set()
            gs = set(g["issues"])
            tp += len(ps & gs); fp += len(ps - gs); fn += len(gs - ps)
            if ps == gs:
                issues_exact += 1
            else:
                ok_all = False
        else:
            fn += len(g["issues"])
        exact += ok_all
        if langs:
            by_lang[langs[i]][0] += ok_all; by_lang[langs[i]][1] += 1
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    res = {
        "n": n,
        "json_valid": valid / n,
        "exact_match": exact / n,
        "field_accuracy": {k: correct[k] / n for k in SCALARS},
        "issues_f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "issues_exact": issues_exact / n,
    }
    res["mean_field_accuracy"] = (sum(res["field_accuracy"].values()) + res["issues_exact"]) / (len(SCALARS) + 1)
    if langs:
        res["exact_by_lang"] = {k: v[0] / v[1] for k, v in sorted(by_lang.items())}
    return res


def report(name, r):
    f = r["field_accuracy"]
    print(f"\n{name}  (n={r['n']})")
    print(f"  JSON valid {r['json_valid']:.1%} | exact match {r['exact_match']:.1%} | mean field accuracy {r['mean_field_accuracy']:.1%} | issues F1 {r['issues_f1']:.3f}")
    print("  " + " | ".join(f"{k} {v:.0%}" for k, v in f.items()))


if __name__ == "__main__":
    data = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
    preds = [json.loads(l)["pred"] for l in open(sys.argv[2], encoding="utf-8")]
    golds = [d["label"] for d in data]
    r = score(golds, preds)
    report(sys.argv[2], r)
    print(json.dumps(r, indent=2))
