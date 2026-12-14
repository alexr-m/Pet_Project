"""Build the labelled datasets from the raw transactions and the academic calendar.

Input : data/transactions_raw.csv, data/calendar.csv
Output: data/transactions_labeled.csv  (one row per transaction)
        data/daily.csv                 (one row per calendar day, zero-spend days included)

Rules (all editable in data/calendar.csv):
  * term_phase  = exams | holidays | classes, by date.
  * days_since_exam = days since the END of the most recent exam period
                      (empty during an exam period and before the first one).
  * post_exam_window = 1 if 1 <= days_since_exam <= WINDOW_DAYS.
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WINDOW_DAYS = 7


def build_daily(tx: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    days = pd.date_range(tx["date"].min(), tx["date"].max(), freq="D")
    daily = pd.DataFrame({"date": days})
    exams = cal[cal.kind == "exam"]
    holidays = cal[cal.kind == "holiday"]

    def phase(d):
        if ((exams.start <= d) & (d <= exams.end)).any():
            return "exams"
        if ((holidays.start <= d) & (d <= holidays.end)).any():
            return "holidays"
        return "classes"

    daily["term_phase"] = daily["date"].map(phase)
    rows = []
    for d, ph in zip(daily["date"], daily["term_phase"]):
        cur = exams[(exams.start <= d) & (d <= exams.end)]
        past = exams[exams.end < d]
        if ph == "exams":
            rows.append((None, cur.iloc[0].exam_type, cur.iloc[0].label))
        elif len(past) == 0:
            rows.append((None, None, None))
        else:
            prev = past.iloc[-1]
            rows.append(((d - prev.end).days, prev.exam_type, prev.label))
    daily[["days_since_exam", "exam_type", "exam_label"]] = pd.DataFrame(rows)
    in_win = daily["days_since_exam"].between(1, WINDOW_DAYS)
    daily["post_exam_window"] = in_win.astype(int)
    daily["window_id"] = daily["exam_label"].where(in_win)
    return daily


def main():
    tx = pd.read_csv(ROOT / "data/transactions_raw.csv", parse_dates=["date"])
    cal = pd.read_csv(ROOT / "data/calendar.csv", parse_dates=["start", "end"])
    daily = build_daily(tx, cal)

    spend = tx.groupby("date")["amount"].agg(spend="sum", n_tx="count")
    daily = daily.merge(spend, left_on="date", right_index=True, how="left")
    daily[["spend", "n_tx"]] = daily[["spend", "n_tx"]].fillna(0)
    daily["n_tx"] = daily["n_tx"].astype(int)

    labeled = tx.merge(daily.drop(columns=["spend", "n_tx"]), on="date", how="left")
    labeled.to_csv(ROOT / "data/transactions_labeled.csv", index=False)
    daily.to_csv(ROOT / "data/daily.csv", index=False)
    print(f"{len(labeled)} transactions, {len(daily)} days "
          f"({daily.date.min().date()} to {daily.date.max().date()})")


if __name__ == "__main__":
    main()
