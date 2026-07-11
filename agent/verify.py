"""
verify.py

Honest accuracy check. You hand-verify a sample of apps against their REAL docs and
put the truth in data/golden.json. This script compares the agent's answers to that
truth on the fields that matter (auth_method, self_serve, existing_mcp, buildable),
prints hits and misses, and writes data/verification.json for the case-study page.

Workflow that produces the "accuracy went up" story:
  1. run the agent with snippet-only evidence  -> label it pass1, verify -> record score
  2. improve (fetch full docs, tighten prompt) -> label pass2, verify -> higher score

golden.json format (fill by hand from the real docs):
[
  {"id": 41, "auth_method": "OAuth2", "self_serve": "self-serve",
   "existing_mcp": "yes", "buildable": "yes", "source": "shopify.dev/docs/api"}
]

Run:
    python agent/verify.py
    python agent/verify.py --label pass2
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "data" / "results.json"
GOLDEN = ROOT / "data" / "golden.json"
OUT = ROOT / "data" / "verification.json"

FIELDS = ["auth_method", "self_serve", "existing_mcp", "buildable"]


def norm(v):
    return str(v).strip().lower().replace("_", " ") if v is not None else ""


def field_match(field, agent_val, truth_val):
    a, t = norm(agent_val), norm(truth_val)
    if not t:
        return None
    if field == "auth_method":
        return t.split()[0] in a or a.split()[0] in t if a and t else False
    return a == t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", default="pass1")
    args = ap.parse_args()

    results = {r["id"]: r for r in json.loads(RESULTS.read_text())}
    golden = json.loads(GOLDEN.read_text())

    checks, misses = [], []
    total = hits = 0
    for g in golden:
        r = results.get(g["id"])
        if not r:
            continue
        row = {"id": g["id"], "app": r["app"], "fields": {}, "source": g.get("source", "")}
        for f in FIELDS:
            m = field_match(f, r.get(f), g.get(f))
            if m is None:
                continue
            total += 1
            hits += 1 if m else 0
            row["fields"][f] = {"agent": r.get(f), "truth": g.get(f), "correct": m}
            if not m:
                misses.append({"id": g["id"], "app": r["app"], "field": f,
                               "agent": r.get(f), "truth": g.get(f)})
        checks.append(row)

    acc = round(100 * hits / total, 1) if total else 0.0
    summary = {
        "label": args.label,
        "sample_size": len(checks),
        "fields_checked": total,
        "correct": hits,
        "accuracy_pct": acc,
        "checks": checks,
        "misses": misses,
    }
    OUT.write_text(json.dumps(summary, indent=2))

    print(f"\n=== Verification ({args.label}) ===")
    print(f"Sample apps checked : {len(checks)}")
    print(f"Field decisions     : {total}")
    print(f"Correct             : {hits}")
    print(f"ACCURACY            : {acc}%\n")
    if misses:
        print("Misses (agent -> truth):")
        for m in misses:
            print(f"  [{m['id']}] {m['app']:<20} {m['field']}: {m['agent']}  ->  {m['truth']}")
    else:
        print("No misses in this sample.")


if __name__ == "__main__":
    main()
