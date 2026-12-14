"""Descriptive analysis + one-way ANOVA with Bonferroni-corrected pairwise t-tests.

Unit of analysis = one calendar day (days without spending count as 0 EUR).
Day groups, in order of priority: exam period > post-exam window (7 d) >
holidays > regular class days.

Outputs: results/table1_group_summary.csv, results/anova_pairwise_bonferroni.csv,
         results/table2_per_window.csv, results/sensitivity.csv,
         figures/fig1_timeline.png, figures/fig2_group_means.png
"""
from itertools import combinations
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
ORDER = ["classes", "post-exam (7 d)", "exams", "holidays"]
COLORS = {"classes": "#9aa3ad", "post-exam (7 d)": "#d9622b",
          "exams": "#d9a441", "holidays": "#7fb7be"}


def assign_group(row):
    if row.term_phase == "exams":
        return "exams"
    if row.post_exam_window == 1:
        return "post-exam (7 d)"
    return row.term_phase


def load_daily():
    d = pd.read_csv(ROOT / "data/daily.csv", parse_dates=["date"])
    d["group"] = d.apply(assign_group, axis=1)
    return d


def main():
    d = load_daily()

    # Table 1: summary per group (mean +/- standard error of the mean)
    rows = []
    for g in ORDER:
        x = d.loc[d.group == g, "spend"]
        rows.append(dict(group=g, days=len(x), mean_eur_day=x.mean(),
                         sem=x.sem(), median_eur_day=x.median(),
                         pct_days_with_spend=100 * (x > 0).mean(), total_eur=x.sum()))
    t1 = pd.DataFrame(rows).round(2)
    t1.to_csv(ROOT / "results/table1_group_summary.csv", index=False)

    # One-way ANOVA across the four groups, then pairwise t-tests with Bonferroni
    samples = [d.loc[d.group == g, "spend"] for g in ORDER]
    f, p = stats.f_oneway(*samples)
    pairs = list(combinations(ORDER, 2))
    pw = []
    for a, b in pairs:
        xa, xb = d.loc[d.group == a, "spend"], d.loc[d.group == b, "spend"]
        t, p_raw = stats.ttest_ind(xa, xb)
        pw.append(dict(a=a, b=b, mean_diff=xa.mean() - xb.mean(), t=t,
                       p_raw=p_raw, p_bonferroni=min(1.0, p_raw * len(pairs))))
    pw = pd.DataFrame(pw).round(4)
    pw.to_csv(ROOT / "results/anova_pairwise_bonferroni.csv", index=False)

    # Table 2: each post-exam window against regular class days
    base = d.loc[d.group == "classes", "spend"].mean()
    rows = []
    for w, g in d[d.post_exam_window == 1].groupby("window_id"):
        rows.append(dict(window=w, exam_type=g.exam_type.iloc[0], days_observed=len(g),
                         transactions=g.n_tx.sum(), total_eur=g.spend.sum(),
                         mean_eur_day=g.spend.mean(), diff_vs_class_days=g.spend.mean() - base))
    t2 = pd.DataFrame(rows).round(2)
    t2.to_csv(ROOT / "results/table2_per_window.csv", index=False)

    # Sensitivity: remove the single largest-spend day inside the post-exam windows
    post = d[d.group == "post-exam (7 d)"]
    trimmed = post.drop(post.spend.idxmax())
    sens = pd.Series(dict(post_mean=round(post.spend.mean(), 2),
                          post_mean_without_top_day=round(trimmed.spend.mean(), 2),
                          top_day=str(post.loc[post.spend.idxmax(), "date"].date()),
                          top_day_eur=round(post.spend.max(), 2),
                          class_mean=round(base, 2)))
    sens.to_csv(ROOT / "results/sensitivity.csv", header=["value"])

    # Figure 1: daily spending timeline
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for g in ["exams", "post-exam (7 d)", "holidays", "classes"]:
        m = d.group == g
        ax.bar(d.date[m], d.spend[m], color=COLORS[g], width=0.9, label=g)
    ax.set_ylabel("Spending (EUR/day)")
    ax.legend(ncol=4, fontsize=8, frameon=False, loc="upper right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig1_timeline.png", dpi=200)

    # Figure 2: mean daily spend per group (error bars = standard error)
    fig, ax = plt.subplots(figsize=(5, 3.4))
    t = t1.set_index("group").loc[ORDER]
    ax.bar(ORDER, t.mean_eur_day, yerr=t["sem"], capsize=4,
           color=[COLORS[g] for g in ORDER])
    ax.set_ylabel("Mean spending (EUR/day)")
    ax.spines[["top", "right"]].set_visible(False)
    plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontsize=8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures/fig2_group_means.png", dpi=200)

    print(t1.to_string(index=False)); print()
    print(f"One-way ANOVA: F={f:.2f}, p={p:.4f}\n")
    print(pw.to_string(index=False)); print()
    print(t2.to_string(index=False)); print()
    print(sens.to_string())


if __name__ == "__main__":
    main()
