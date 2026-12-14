# The post-exam splurge: does my spending rise after exams?

Personal data-mining project (pet project). I analyse my own discretionary spending
between 28 January and 24 July 2026 (bank transactions plus cash tickets) to answer one
question: **do I spend more in the 7 days after an exam than on other days, and is any
difference better explained by stress relief or by free time?**

The three-page report is in [`report/report.pdf`](report/report.pdf) (IEEE conference format;
LaTeX source in `report/report.tex`).

## Main results
Mean spending per day (178 days, days without spending count as 0 EUR):

| Group | Days | Mean (EUR/day) | Days with spending |
|---|---|---|---|
| Regular class days | 82 | 3.95 | 41% |
| Post-exam windows (7 days) | 28 | 7.12 | 46% |
| Exam periods | 29 | 2.07 | 31% |
| Holidays | 39 | 7.82 | 67% |

* One-way ANOVA: F(3, 174) = 3.89, p = 0.010.
* After Bonferroni correction (6 pairwise t-tests) only **exams vs. holidays** is significant (p = 0.033).
  Post-exam vs. class days: p = 0.47, so the higher post-exam spending is a tendency, not a proven difference.
* The isolation forest flags 7 anomalous (high-spending) days; 2 of them fall in post-exam windows (28.6%)
  while 15.7% of the days are post-exam.
* Apriori rules show that, after exams, spending tends to be on leisure and with friends
  (lift 3.68, 7 days); every rule relies on few days, so they are exploratory.

![Daily spending](figures/fig1_timeline.png)

## Repository layout
```
data/
  transactions_raw.csv        one row per transaction (no derived labels)
  calendar.csv                exam periods and holidays (edit here to change the labels)
  transactions_labeled.csv    raw + term phase / days since exam (generated)
  daily.csv                   one row per day, zero-spend days included (generated)
src/
  prepare.py                  builds the labelled datasets from raw data + calendar
  analysis.py                 group tables, ANOVA + Bonferroni, figures 1-2
  outliers.py                 isolation forest (adapted from PS07), figure 3
  baskets.py                  Apriori rules (adapted from PS04)
results/                      CSV tables written by the scripts
figures/                      PNG figures written by the scripts
report/                       report (PDF + LaTeX source)
```

## How to reproduce
```
pip install -r requirements.txt
python src/prepare.py      # labels each day (phase, days since exam, post-exam window)
cd src
python analysis.py         # group means, ANOVA + Bonferroni, per-window table, figures 1-2
python outliers.py         # isolation forest over daily spending, figure 3
python baskets.py          # Apriori rules over daily baskets
```
Random seeds are fixed, so the outputs are deterministic. To change what counts as an exam
period or a holiday, edit `data/calendar.csv` and run the scripts again.

## Data dictionary
| column | meaning |
|---|---|
| date | transaction date |
| amount | EUR, positive = money spent |
| description | simplified label of the purchase |
| with_whom | Solo / Friends / Partner / Family (categories only, no names) |
| category | spending category |
| source | bank or cash |
| term_phase | exams / holidays / classes (from `calendar.csv`) |
| days_since_exam | days since the end of the last exam period (empty during exams) |
| exam_type, exam_label | midterm or final; M2, F2, M3, F3 |
| post_exam_window | 1 if 1 to 7 days after an exam period |

## Methods
* **Unit of analysis:** one calendar day. Each day belongs to one group, in priority order:
  exam period, post-exam window, holidays, regular class days.
* **ANOVA + pairwise t-tests** with Bonferroni correction (6 comparisons between 4 groups).
* **Isolation forest** (PS07): 100 trees over days described by (spend, number of transactions);
  a day is an outlier if its score is above 0.5. Compared with PS07, leaves holding many identical
  days (0 EUR) get the usual depth correction, otherwise the most common days would look like outliers.
* **Apriori** (PS04): baskets are the 82 days with at least one purchase; items are period,
  with whom and category (minimum support 0.08, confidence 0.4, lift 1.2).

## Limitations
* Only 4 post-exam windows exist, so per-window results are descriptive.
* Cash spending comes from tickets and notes and is probably incomplete.
* One category of spending was excluded for privacy, so totals are not exhaustive.
* Stress and boredom were not recorded at the time; term phase and holidays are only proxies.
* The window after the last final falls inside the summer holidays; those 7 days count as post-exam.
* Daily spending is skewed and full of zeros, so the ANOVA p-values are indicative.
* Observational data from one person: associations, not causes.

## Privacy
Only my own spending. Other people appear only as the categories Friends / Partner / Family.
