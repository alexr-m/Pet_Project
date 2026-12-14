"""Outlier analysis with an isolation forest (adapted from Practice Session PS07).

Question: are my unusually high-spending days concentrated in the post-exam windows?
Each day is a point described by (spend, n_tx). Days that are easy to isolate
(shallow in the trees) get a high outlier score.

Output: results/outlier_days.csv, results/outlier_summary.csv, figures/fig3_outliers.png
"""
import random
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numpy import euler_gamma
from scipy.special import digamma

from analysis import load_daily, COLORS

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["spend", "n_tx"]
NUM_TREES = 100
MIN_ITEMS = 1
SCORE_THRESHOLD = 0.5        # usual isolation-forest cut: a score clearly above 0.5 means "outlier"
random.seed(42)
np.random.seed(42)


# --- functions from PS07 (same logic) ---------------------------------------------
def pick_random_dimension(df, columns_to_ignore):
    candidates = [c for c in df if c not in columns_to_ignore]
    return random.choice(candidates)


def pick_random_split(df, dimension):
    return random.uniform(np.min(df[dimension]), np.max(df[dimension]))


def split_dataset(df, dimension, split):
    mask = df[dimension] <= split
    return df[mask], df[~mask]


def isolation_tree(data, columns_to_ignore, min_items):
    # Extra stop rule (not in PS07): many days are identical (0 EUR, 0 transactions)
    # and cannot be split any further, so identical points form a leaf.
    identical = len(data.drop_duplicates(subset=[c for c in data if c not in columns_to_ignore])) == 1
    if len(data) <= min_items or identical:
        return {"contents": data}
    dimension = pick_random_dimension(data, columns_to_ignore)
    split = pick_random_split(data, dimension)
    df1, df2 = split_dataset(data, dimension, split)
    return {"dimension": dimension, "split": split,
            "left": isolation_tree(df1, columns_to_ignore, min_items),
            "right": isolation_tree(df2, columns_to_ignore, min_items)}


def isolation_forest(df, columns_to_ignore, min_items, num_trees):
    return [isolation_tree(df, columns_to_ignore, min_items) for _ in range(num_trees)]


def harmonic(s):
    return digamma(s + 1) + euler_gamma


def leaf_adjustment(n):
    # Not in PS07: a leaf holding n identical days (e.g. ~100 days of 0 EUR) is not
    # "shallow because it is rare", so its depth is increased by the average depth
    # needed to separate n points (c(n) in the isolation forest paper).
    return 0.0 if n <= 1 else 2.0 * harmonic(n - 1.0) - (2.0 * (n - 1) / n)


def find_element_depth_aux(tree, column_name, column_value, depth):
    if "contents" in tree:
        data = tree["contents"]
        if (data[column_name] == column_value).any():
            return depth + leaf_adjustment(len(data))
        return None
    in_left = find_element_depth_aux(tree["left"], column_name, column_value, depth + 1)
    if in_left is None:
        return find_element_depth_aux(tree["right"], column_name, column_value, depth + 1)
    return in_left


def find_average_depth(forest, column_name, column_value):
    depths = [find_element_depth_aux(t, column_name, column_value, 0) for t in forest]
    return float(sum(depths)) / float(len(forest))


def outlier_score_factory(df):
    n = len(df.index)
    c_n = 2.0 * harmonic(n - 1.0) - (2.0 * (n - 1) / n)
    return lambda d: 2.0 ** (-d / c_n)
# ----------------------------------------------------------------------------------


def main():
    d = load_daily().reset_index(drop=True)
    d["id"] = d.index
    points = d[["id"] + FEATURES].copy()

    forest = isolation_forest(points, ["id"], MIN_ITEMS, NUM_TREES)
    score = outlier_score_factory(points)
    d["avg_depth"] = [find_average_depth(forest, "id", i) for i in d["id"]]
    d["outlier_score"] = d["avg_depth"].map(score)

    cutoff = SCORE_THRESHOLD
    d["is_outlier"] = d["outlier_score"] > cutoff
    out = d[d.is_outlier].sort_values("outlier_score", ascending=False)
    out = out.assign(outlier_score=out.outlier_score.round(3))
    out[["date", "spend", "n_tx", "group", "outlier_score"]].to_csv(
        ROOT / "results/outlier_days.csv", index=False)

    n_post = (d.group == "post-exam (7 d)").sum()
    summary = pd.Series(dict(
        days=len(d), outlier_days=int(d.is_outlier.sum()),
        share_of_days_post_exam_pct=round(100 * n_post / len(d), 1),
        outliers_in_post_exam=int((out.group == "post-exam (7 d)").sum()),
        share_of_outliers_post_exam_pct=round(100 * (out.group == "post-exam (7 d)").mean(), 1)))
    summary.to_csv(ROOT / "results/outlier_summary.csv", header=["value"])

    fig, ax = plt.subplots(figsize=(5, 3.4))
    for g, c in COLORS.items():
        m = d.group == g
        ax.scatter(d.spend[m], d.outlier_score[m], s=14, color=c, label=g, alpha=0.8)
    ax.axhline(cutoff, color="black", lw=0.8, ls="--")
    ax.set_xlabel("Spending (EUR/day)")
    ax.set_ylabel("Outlier score")
    ax.legend(fontsize=7, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig3_outliers.png", dpi=200)

    print(out[["date", "spend", "n_tx", "group", "outlier_score"]].to_string(index=False))
    print(); print(summary.to_string())


if __name__ == "__main__":
    main()
