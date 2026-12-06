"""ISM2411 Capstone: Finance (Small-Business Loan Portfolio) Analysis
Author: Victoria Merchan
Date:   December 6, 2026

Module 13 Data Quality Observations (from raw inspection):
  - Raw dataset has 5,000 rows and 11 columns, including 40 exact duplicate rows.
  - Column names contain spaces and capital letters.
  - application_date has 30 missing values and is stored as text (about 73 more fail to parse, e.g. "TBD").
  - loan_amount and profit are stored as text with "$" and "," characters; profit has negative
    values that are real losses on defaulted loans (keep these rows).
  - industry has 44 spellings for 8 industries (capitals, extra spaces) plus two misspellings,
    "Resturants" and "Constrction".
  - region is missing in 128 rows (2.6%); credit_score is missing in 91 rows (1.8%).
  - employees has an impossible value of 9999 in 3 rows (a placeholder) and 0 in 24 rows.

Business Questions:
  1. How does the default rate change as credit scores fall?
  2. Which industries make the bank money, and which lose it?
  3. Do riskier borrowers pay enough extra interest to cover the losses?

AI Disclosure: I used Claude (an AI assistant) to help write and check this script, the charts and
the written report.
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

os.makedirs("charts", exist_ok=True)
sns.set_theme(style="whitegrid")

BLUE = "#1f4e79"   # main colour
GREY = "#9db4c8"   # supporting colour
RED = "#b23a48"    # losses


def money(x, pos=None):
    """Format a number as dollars, with a minus sign in front for negatives."""
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names
# Reason: spaces and capitals ("Loan Amount") make columns awkward to type and easy to misspell.
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Remove duplicates
# Reason: 40 rows are exact copies (the same loan listed twice) and would double-count profit.
print("Duplicate rows:", df.duplicated().sum())
df = df.drop_duplicates()

# Fix category typos: case and spaces first, then the misspellings that value_counts() shows
# Reason: 44 raw spellings hide only 8 real industries, so groupby would split one industry into many.
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
print(df["industry"].value_counts())

# Fix money stored as text: strip "$" and ",", convert to float
# Reason: text cannot be summed. A loss written "-$84,596.43" becomes -84596.43.
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False).str.replace(",", "", regex=False).astype(float)

# Parse application_date; try to rescue real dates typed another way
# Reason: the first pass only understands one format, so "March 29 2025" becomes NaT even though
# it is a real date. A second pass with format="mixed" recovers those. Junk like "TBD" or
# "00/00/0000" stays NaT because there is no date to recover.
parsed = pd.to_datetime(df["application_date"], errors="coerce")
needs_rescue = parsed.isna() & df["application_date"].notna()
parsed = parsed.fillna(
    pd.to_datetime(df.loc[needs_rescue, "application_date"], format="mixed", errors="coerce")
)
df["application_date"] = parsed
# Rows with no usable date are KEPT. Reason: none of my three questions use the date, and dropping
# them would throw away loans (and their profit) for no benefit.
print("Dates still missing after cleaning:", df["application_date"].isna().sum())

# Keep rows missing credit_score (do NOT drop them)
# Reason: those 91 loans still have a real industry, status and profit, so dropping them would
# change the industry totals for no reason. Only Q1 and Q3 need the score, so those two questions
# use a separate `scored` table that leaves the unscored loans out.
print("Loans with no credit score:", df["credit_score"].isna().sum())
df["credit_score"] = df["credit_score"].astype("Int64")

# Fill missing region with "Unknown"
# Reason: region is text, so no mean/median exists, and I do not use it in my questions.
# Keeping the loans with an explicit label is safer than dropping them.
df["region"] = df["region"].fillna("Unknown")

# Handle the impossible employee counts
# Reason: 9999 is a placeholder someone typed, not a real business size. Only the employee count
# is wrong (the loan and its profit are real), so I blank that value instead of dropping the loan.
df["employees"] = df["employees"].replace(9999, pd.NA)
# 24 loans list 0 employees. That is suspicious but possible (e.g. a sole proprietor), so I keep them.

# Keep negative profits
# Reason: every negative profit is a Default, so these are real losses the bank absorbed.
# Removing them would make the portfolio look far more profitable than it is.
print("Negative-profit rows kept:", (df["profit"] < 0).sum())

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["is_default"] = df["loan_status"] == "Default"

# Credit bands follow common FICO ranges
bins = [0, 580, 670, 740, 800, 900]
labels = ["Poor\n(<580)", "Fair\n(580-669)", "Good\n(670-739)", "Very Good\n(740-799)", "Exceptional\n(800+)"]
df["credit_band"] = pd.cut(df["credit_score"].astype(float), bins=bins, labels=labels, right=False)
scored = df.dropna(subset=["credit_score"])   # used for Q1 and Q3 only
print(f"Loans with a credit score (used for Q1 and Q3): {len(scored):,} of {len(df):,}")

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
print("\nLoan status counts:")
print(df["loan_status"].value_counts())
total_profit = df["profit"].sum()
print(f"\nTotal portfolio profit: {money(total_profit)} across {len(df):,} loans")
# Note: 67% of loans are still "Current", so they have no final outcome yet.
# "Default rate" below means defaults divided by ALL loans in the group.

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1: How does the default rate change as credit scores fall?
by_band = scored.groupby("credit_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("is_default", lambda s: s.mean() * 100),
    avg_interest=("interest_rate", "mean"),
    net_profit=("profit", "sum"),
).reset_index()
print(by_band)

# Chart choice: bars in score order show a steady change across ordered groups.
fig, ax = plt.subplots(figsize=(8, 5))
bars = ax.bar(by_band["credit_band"], by_band["default_rate"], color=BLUE)
ax.bar_label(bars, labels=[f"{v:.1f}%" for v in by_band["default_rate"]], padding=3)
ax.set_title("Default Rate by Credit Score Band")
ax.set_xlabel("Credit Score Band")
ax.set_ylabel("Default Rate (% of loans)")
ax.set_ylim(0, by_band["default_rate"].max() * 1.15)
plt.tight_layout()
plt.savefig("charts/q1_default_by_credit.png", dpi=150, bbox_inches="tight")
plt.close()

low, high = by_band.iloc[0], by_band.iloc[-1]
ratio = low["default_rate"] / high["default_rate"]
print(f"Q1: default rate rises from {high['default_rate']:.1f}% (800+) to {low['default_rate']:.1f}% (<580), "
      f"about {ratio:.0f}x higher")
# Q1 finding: The default rate climbs steadily as credit scores fall, from 0.9% for scores of 800+
# to 26.9% for scores under 580, about 29 times higher.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: Which industries make the bank money, and which lose it?
by_ind = (
    df.groupby("industry").agg(
        loans=("loan_id", "count"),
        net_profit=("profit", "sum"),
        default_rate=("is_default", lambda s: s.mean() * 100),
    ).reset_index().sort_values("net_profit")
)
print(by_ind)

# Chart choice: horizontal bars, because industry names are long and the bars must show both
# gains and losses; colour separates profit (blue) from loss (red).
fig, ax = plt.subplots(figsize=(9, 5.5))
colors = [RED if v < 0 else BLUE for v in by_ind["net_profit"]]
bars = ax.barh(by_ind["industry"], by_ind["net_profit"], color=colors)
ax.bar_label(bars, labels=[money(v) for v in by_ind["net_profit"]], padding=3)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Net Profit by Industry")
ax.set_xlabel("Net Profit ($)")
ax.set_ylabel("Industry")
# Millions on the axis keep the tick labels from running into each other
ax.xaxis.set_major_formatter(
    plt.FuncFormatter(lambda x, pos: f"-${abs(x) / 1e6:.0f}M" if x < 0 else f"${x / 1e6:.0f}M")
)
lo, hi = by_ind["net_profit"].min(), by_ind["net_profit"].max()
ax.set_xlim(lo * 1.4, hi * 1.45)
plt.tight_layout()
plt.savefig("charts/q2_profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.close()

rest = by_ind[by_ind["industry"] == "Restaurants"].iloc[0]
other_losers = by_ind[(by_ind["net_profit"] < 0) & (by_ind["industry"] != "Restaurants")]["net_profit"].sum()
print(f"Q2: Restaurants lost {money(abs(rest['net_profit']))} ({rest['default_rate']:.1f}% default rate); "
      f"the other money-losing industries lost {money(abs(other_losers))} combined")
# Q2 finding: Restaurants lost $4,605,903 on 688 loans (a 19.8% default rate), more than the other
# three money-losing industries combined ($1,829,105), while Technology, Professional Services and
# Healthcare earned $1.97M, $1.71M and $1.39M.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: Do riskier borrowers pay enough extra interest to cover the losses?
# Chart choice: bars of net profit per band show directly whether each group makes or loses money;
# the average interest rate is written under each band so the extra interest is visible too.
fig, ax = plt.subplots(figsize=(9, 5.5))
colors = [RED if v < 0 else BLUE for v in by_band["net_profit"]]
bars = ax.bar(range(len(by_band)), by_band["net_profit"], color=colors)
ax.bar_label(bars, labels=[money(v) for v in by_band["net_profit"]], padding=3)
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xticks(range(len(by_band)))
ax.set_xticklabels([f"{b}\n{r:.1f}% avg rate" for b, r in zip(by_band["credit_band"], by_band["avg_interest"])])
ax.set_title("Net Profit by Credit Band (with Average Interest Rate)")
ax.set_xlabel("Credit Score Band and Average Interest Rate")
ax.set_ylabel("Net Profit ($)")
ax.yaxis.set_major_formatter(plt.FuncFormatter(money))
lo, hi = by_band["net_profit"].min(), by_band["net_profit"].max()
ax.set_ylim(lo * 1.2, hi * 1.25)
plt.tight_layout()
plt.savefig("charts/q3_interest_vs_losses.png", dpi=150, bbox_inches="tight")
plt.close()

fair = by_band.iloc[1]
print(f"Q3: Fair band pays {fair['avg_interest']:.1f}% avg interest vs {high['avg_interest']:.1f}% for 800+, "
      f"yet lost {money(abs(fair['net_profit']))}")
# Q3 finding: No. Borrowers under 670 pay 12.1% to 15.1% on average, about double the 7.1% to 7.4%
# paid by the top two bands, yet the Fair band lost $4,952,484 and the Poor band lost $247,514. Only
# borrowers with scores of 670 and above were profitable.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.drop(columns=["credit_band"]).to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")