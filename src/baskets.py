"""Basket analysis with apriori (adapted from Practice Session PS04).

Each day with at least one purchase is a "basket". Its items are the period the day
belongs to, who I was with and the spending categories. Rules that involve the
post-exam period show what I tend to do after exams.

Output: results/basket_rules.csv
"""
from pathlib import Path
import pandas as pd
from apyori import apriori

from analysis import load_daily

ROOT = Path(__file__).resolve().parents[1]
MIN_SUPPORT = 0.08
MIN_CONFIDENCE = 0.4
MIN_LIFT = 1.2


def interpret_apyori_output(results):
    """Same helper as in PS04: one dict per rule."""
    rules = []
    for rec in results:
        if len(rec.items) > 1:
            for r in rec.ordered_statistics:
                rules.append(dict(antecedent=sorted(r.items_base), consequent=sorted(r.items_add),
                                  support=rec.support, confidence=r.confidence, lift=r.lift))
    return rules


def main():
    d = load_daily()[["date", "group"]]
    tx = pd.read_csv(ROOT / "data/transactions_labeled.csv", parse_dates=["date"])
    tx = tx.merge(d, on="date")
    baskets = []
    for date, g in tx.groupby("date"):
        items = {f"period={g.group.iloc[0]}"}
        items |= {f"with={w}" for w in g.with_whom}
        items |= {f"cat={c}" for c in g.category}
        baskets.append(sorted(items))

    results = list(apriori(baskets, min_support=MIN_SUPPORT,
                           min_confidence=MIN_CONFIDENCE, min_lift=MIN_LIFT))
    rules = pd.DataFrame(interpret_apyori_output(results))
    if rules.empty:
        print("No rules found with these thresholds.")
        return
    rules["antecedent"] = rules.antecedent.map(" + ".join)
    rules["consequent"] = rules.consequent.map(" + ".join)
    rules = rules.sort_values("lift", ascending=False).round(3)
    rules.to_csv(ROOT / "results/basket_rules.csv", index=False)

    print(f"{len(baskets)} baskets (days with at least one purchase)")
    mask = rules.antecedent.str.contains("post-exam") | rules.consequent.str.contains("post-exam")
    print("\nRules involving the post-exam period:")
    print(rules[mask].to_string(index=False) if mask.any() else "  none")
    print(f"\nAll rules: {len(rules)} (saved to results/basket_rules.csv)")


if __name__ == "__main__":
    main()
