"""CLI script to print weekly reports for each week in data/reviews.csv."""
from __future__ import annotations

from datetime import datetime, timedelta
from reviews import load_reviews, weekly_report

def main():
    rows = load_reviews()
    if not rows:
        print("No reviews found in data/reviews.csv.")
        return

    dates = [r["date"] for r in rows if r.get("date")]
    if not dates:
        print("No dates found in reviews.")
        return

    min_date = min(dates)
    start_dt = datetime.strptime(min_date, "%Y-%m-%d").date()
    start_dt = start_dt - timedelta(days=start_dt.weekday())

    print("=" * 70)
    print("TIFFINROCKET WEEKLY CUSTOMER COMPLAINT INTELLIGENCE REPORTS")
    print("=" * 70)

    for w in range(4):
        week_start = (start_dt + timedelta(weeks=w)).isoformat()
        report = weekly_report(rows, week_start)
        print(f"\nWeek {w+1} (Starting {week_start}):")
        if not report:
            print("  No qualifying negative complaints this week.")
        for item in report:
            print(f"  - Theme: {item['theme']:<15} | Count: {item['count']:<3} | Example: \"{item['example']}\"")
    print("\n" + "=" * 70)

if __name__ == "__main__":
    main()
