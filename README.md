# Second Visit

A customer retention decision tool built using the UCI Online Retail II dataset.

[Live application](https://second-visit-9vetaxr5kmdxqbhpfy43ni.streamlit.app/) · [Source code](https://github.com/ag-coder05/second-visit)

## The business question

An online retailer has a limited retention budget. Which customers should
receive an offer when both their probability of leaving and their
potential future spending vary substantially?

I compared three targeting strategies using historical customer behaviour
and evaluated their simulated financial outcomes on future time windows.

## Recommendation

Prioritise the 190 customers with the highest positive expected
net value within the $2,850 retention budget, as this strategy
outperformed both alternatives across all four evaluation windows.

At a 25% save rate and 30% gross margin, the final backtest
generated $3,321 in simulated net profit and a 116.54% ROI,
with a 95% customer-bootstrap profit interval of $1,700–$5,531.

The biggest risk is the unverified save rate, so run a randomised
pilot to establish whether campaign effectiveness exceeds the
estimated 11.55% break-even rate for the original customer selection.

## Final campaign results

The final evaluation uses 1,904 eligible customers observed on
10 September 2011, followed for 90 days.

| Strategy | Contacts | Churners reached | Net profit | ROI |
|---|---:|---:|---:|---:|
| Recency | 190 | 85 | -$1,184.86 | -41.57% |
| Churn risk | 190 | 109 | -$1,779.63 | -62.44% |
| Expected value | 190 | 55 | $3,321.46 | 116.54% |

Churn-risk targeting identified the most customers who subsequently
churned. Expected-value targeting generated the highest simulated
profit by prioritising the financial value of each intervention.

## A. Data preparation

The original workbook contains 1,067,371 transaction lines across
two worksheets.

Both worksheets include transactions from 1–9 December 2010.
I matched transaction lines across these worksheets using all eight
original fields and an occurrence number.

This identified 22,523 duplicated lines representing £377,488.45
in signed revenue. Repeated lines within an individual worksheet
were preserved.

### Revenue reconciliation

| Category | Rows | Signed revenue (GBP) |
|---|---:|---:|
| Raw total | 1,067,371 | 19,287,250.568 |
| Worksheet overlap | 22,523 | 377,488.450 |
| Missing customer ID | 229,328 | 2,724,769.220 |
| Negative price | 5 | -158,676.140 |
| Zero price | 6,024 | 0.000 |
| Retained | 809,491 | 16,343,669.038 |

Each excluded row receives one primary reason. Monetary amounts are
represented internally in ten-thousandths of a pound to preserve
fractional unit prices.

The resulting customer table contains 5,939 unique customer IDs.

### Cancellations

Returns are matched against earlier purchases using customer ID,
product code and unit price. The most recent eligible purchase is
matched first, with partial returns supported.

| Measure | Result |
|---|---:|
| Gross purchases | £17,431,551.18 |
| Total return value | £1,087,882.14 |
| Matched return value | £740,557.10 |
| Unmatched return value | £347,325.04 |
| Return value matched | 68.07% |
| Median matched return delay | 10 days |
| 95th percentile delay | 154 days |

Unmatched credits remain in signed customer spending. Matching is
approximate because the workbook does not consistently identify
the original invoice for every refund.

### Other data-quality decisions

- Anonymous transactions are excluded from customer modelling and
  retained in the financial reconciliation.
- Wholesale behaviour is approximated using the 99th percentile of
  order value in the initial training history (£3,185.05).
- Extreme spending is preserved for financial calculations.
- Customers appearing in multiple countries retain one identity,
  using their latest valid purchase country.
- Seasonal variation is examined using chronological evaluation
  windows and a Q4 indicator.

## B. Temporal backtesting

An active customer has at least one purchase with positive remaining
quantity in the 90 days before the cutoff.

Churn is defined as no valid purchase during the next 90 days.

Single-order customers remain eligible because they represent an
important part of the retention problem.

| Cutoff | Outcome end (exclusive) | Customers | Churn rate |
|---|---|---:|---:|
| 2010-07-01 | 2010-09-29 | 2,018 | 42.81% |
| 2010-10-01 | 2010-12-30 | 2,028 | 36.69% |
| 2011-01-01 | 2011-04-01 | 2,643 | 57.59% |
| 2011-04-01 | 2011-06-30 | 1,774 | 41.83% |
| 2011-09-10 | 2011-12-09 | 1,904 | 30.99% |

The first snapshot provides initial training data. Each subsequent
snapshot is evaluated using all earlier snapshots whose outcome
windows have finished.

The final prediction horizon excludes the partially recorded
9 December 2011.

### Leakage checks

Features use transactions strictly before the cutoff.

Labels use purchases in the half-open interval from the cutoff
to 90 days later, accounting for refunds observed before that
horizon ends.

The test suite compares historical features calculated from a
truncated transaction history against features calculated after
adding future purchases, cancellations and country changes.

It also checks cutoff boundaries, overlapping horizons, partial
returns and the historical wholesale threshold.

A later cancellation cannot retrospectively change a previously
constructed snapshot. Consequently, a purchase that is still valid
at prediction time may subsequently be reversed. This is an
operational limitation of the available information.

### Late cancellations and point-in-time information

A purchase may be recorded before a prediction cutoff and
subsequently cancelled. At the time of prediction, the eventual
cancellation is unknown.

I interpreted the leakage requirement using point-in-time transaction
availability. Each snapshot includes only purchases and cancellations
recorded before its cutoff. Fully reversed purchases known at that
time are excluded from valid purchase activity.

A stricter retrospective exclusion of every purchase eventually
cancelled would require information from after the prediction date.
I therefore measured the impact of these later reversals separately.

| Cutoff | Fully reversed historical invoices | Customers losing active status retrospectively |
|---|---:|---:|
| July 2010 | 2 | 0 |
| October 2010 | 14 | 6 |
| January 2011 | 8 | 1 |
| April 2011 | 5 | 1 |
| September 2011 | 3 | 1 |

These counts use the available transaction history through the end
of the dataset and the project's approximate return-matching rule.
Later cutoffs have less follow-up time.

The retrospective diagnostic is excluded from model training,
customer eligibility decisions and policy selection.

[Late cancellation audit](reports/late_returns.csv)

## C. Churn prediction

The baseline estimates churn probabilities from historical recency
bands with smoothing towards the training population's churn rate.

The second model uses regularised logistic regression with RFM,
customer tenure, product diversity, return behaviour, geography,
wholesale behaviour and seasonal features.

Skewed nonnegative features receive a log1p transformation.
Imputation and standardisation are fitted independently on each
training fold.

### Out-of-time performance

| Cutoff | Model | PR-AUC | ROC-AUC | Brier |
|---|---|---:|---:|---:|
| Oct 2010 | Recency | 0.3913 | 0.5426 | 0.2376 |
| Oct 2010 | Logistic | 0.5654 | 0.7163 | 0.2064 |
| Jan 2011 | Recency | 0.6627 | 0.6422 | 0.2555 |
| Jan 2011 | Logistic | 0.7864 | 0.7726 | 0.2211 |
| Apr 2011 | Recency | 0.4742 | 0.5754 | 0.2421 |
| Apr 2011 | Logistic | 0.6213 | 0.7444 | 0.2031 |
| Sep 2011 | Recency | 0.3790 | 0.5973 | 0.2304 |
| Sep 2011 | Logistic | 0.5088 | 0.7348 | 0.2099 |

PR-AUC is reported using average precision.

Logistic regression performed better on all three metrics across
the four evaluation windows.

### Probability reliability

![Reliability curves](reports/reliability.png)

The final model predicted an average churn probability of 46.59%
against observed churn of 30.99%.

The model ranks customers reasonably well, but its probability
estimates are sensitive to changes in the underlying churn rate.
This limits confidence in absolute financial forecasts.

I chose regularised logistic regression because the available
customer features are relatively compact, probability estimates
are needed for financial targeting and model coefficients provide
an interpretable starting point.

The regularisation strength was fixed before final evaluation.
The preprocessing pipeline was fitted separately on each training
population. Customer identifiers and future outcomes were excluded
from the model inputs.

## D. Budget allocation

Default campaign assumptions:

| Parameter | Value |
|---|---:|
| Budget | $2,850 |
| Contact cost | $15 |
| Gross margin | 30% |
| Save rate | 25% |
| Maximum contacts | 190 |

Expected spending is the last 90 days of signed spending, floored
at zero for targeting.

### Targeting policies

- **A — Recency.** Contact customers with the longest time since
  their previous purchase.
- **B — Churn risk.** Contact customers with the highest predicted
  probability of churn.
- **C — Expected value.** Contact customers with the highest positive
  expected net value, subject to the available budget.

Expected net value:

```text
P(churn) × save rate × gross margin × expected spending − contact cost
```

Historical simulated net profit:

```text
Observed churn × save rate × gross margin × expected spending − contact cost
```

The second calculation is summed across selected customers.
Observed churn labels are used only after customer selection.

### Simulated profit across evaluation windows

| Cutoff | Recency | Churn risk | Expected value |
|---|---:|---:|---:|
| Oct 2010 | -$482.81 | -$1,795.86 | $7,245.75 |
| Jan 2011 | $900.14 | -$1,604.67 | $12,053.72 |
| Apr 2011 | -$364.29 | -$1,508.76 | $4,917.68 |
| Sep 2011 | -$1,184.86 | -$1,779.63 | $3,321.46 |

Expected-value targeting generated the highest simulated profit
in every evaluation window.

## Stretch 1 — Customer slice audit

I evaluated the model and targeting policies separately across
customer type, purchase behaviour and geography.

Each policy was applied to the full eligible population before
calculating segment-level outcomes, preserving the original
campaign budget.

### Final test results

| Segment | Customers | Actual churn | ROC-AUC | Net profit | ROI |
|---|---:|---:|---:|---:|---:|
| Retail | 1,874 | 31.38% | 0.7300 | $3,000.28 | 119.77% |
| Wholesale proxy | 30 | 6.67% | 0.9643 | $321.18 | 93.10% |
| Repeat buyers | 1,331 | 22.16% | 0.7184 | $1,368.05 | 76.64% |
| Single-order buyers | 573 | 51.48% | 0.5413 | $1,953.41 | 183.42% |
| UK | 1,705 | 31.20% | 0.7390 | $2,261.89 | 110.88% |
| International | 199 | 29.15% | 0.6939 | $1,059.57 | 130.81% |

Financial results use expected-value targeting under the default
campaign assumptions.

Each pair of rows represents a separate partition of the same
customer population. Profit should be summed within a dimension
only.

### Main findings

- Retail customers contributed 90.33% of simulated net profit.
- Single-order customers contributed 58.81% of profit despite
  having the weakest churn-ranking performance.
- The single-order segment had the largest average probability
  overestimation at 19.69 percentage points.
- International customers represented 10.45% of the population
  and contributed 31.90% of profit.
- Wholesale performance estimates are uncertain because this
  segment contains only 30 customers and two observed churners.

### Wholesale sensitivity

After excluding wholesale-proxy customers and reallocating the
original budget, expected-value targeting generated $3,083.91
in simulated profit with a 108.21% ROI.

The strategy retained approximately 92.85% of its original
profit in this scenario.

### Profit concentration

| Largest positive contributions removed | Remaining net profit |
|---|---:|
| Top 1 | $2,776.06 |
| Top 5 | $1,718.97 |
| Top 10 | $1,033.38 |
| Top 20 | -$33.61 |

The 20 largest positive contributions accounted for 62.75%
of all positive simulated profit.

This retrospective analysis removes contributions without
reallocating the campaign budget. It highlights sensitivity
to a relatively small number of high-value outcomes.

### Supporting reports

- [Segment model performance](reports/slice_model_metrics.csv)
- [Segment policy performance](reports/slice_policy_metrics.csv)
- [Wholesale sensitivity](reports/wholesale_sensitivity.csv)
- [Profit concentration](reports/profit_concentration.csv)

## Stretch 2 — Statistical drift and seasonality

I compared six customer features across four evaluation windows
using Population Stability Index (PSI) and the two-sample
Kolmogorov–Smirnov (KS) statistic.

The initial July 2010 training snapshot provides the reference
population. PSI bin boundaries are fitted once using this snapshot
and reused across comparisons.

Empty bin proportions are floored at 1e-6 and renormalised
to avoid undefined logarithms.

### Feature drift

| Feature | Oct 2010 PSI | Jan 2011 PSI | Apr 2011 PSI | Sep 2011 PSI |
|---|---:|---:|---:|---:|
| Recency | 0.0396 | 1.6049 | 0.0418 | 0.0474 |
| 90-day frequency | 0.0032 | 0.0194 | 0.0146 | 0.0021 |
| 180-day frequency | 0.0118 | 0.0049 | 0.0330 | 0.0131 |
| 90-day spending | 0.0092 | 0.0262 | 0.0096 | 0.0082 |
| Average order value | 0.0090 | 0.0087 | 0.0118 | 0.0069 |
| Product diversity | 0.0070 | 0.0084 | 0.0154 | 0.0059 |

Twenty-three of the 24 comparisons recorded PSI below 0.10.

The PSI thresholds are descriptive monitoring guidelines.
KS statistics are reported as distributional effect sizes.
Repeated customers across windows and tied observations limit
the interpretation of conventional independent-sample p-values.

### Investigating January recency

January 2011 recency produced PSI 1.6049 and KS 0.2256.
Median recency increased from 28 to 40 days.

The last recorded purchase before the January cutoff occurred
on 23 December 2010. Consequently, the January snapshot contained
no customers in the 0–3 day recency bin, compared with 231 in
the reference population.

This empty bin substantially increased PSI. The observed gap
could reflect a holiday closure or incomplete transaction coverage.

### Q4 seasonality

| Metric | Non-Q4 | Q4 |
|---|---:|---:|
| Average monthly purchasing customers | 944.89 | 1,328.67 |
| Average monthly purchase invoices | 1,331.83 | 2,036.33 |
| Average daily net revenue | £19,363.59 | £29,571.68 |
| Average daily purchase invoices | 43.89 | 66.63 |

Average daily net revenue was 52.72% higher during the observed
Q4 months. December 2011 was excluded because it was incomplete.

Comparing the January snapshot's Q4 purchase history against
the remaining snapshots produced recency PSI of 1.7609 and
KS of 0.2511.

The October prediction cutoff produced recency PSI of 0.1027
and KS of 0.1376 against the other cutoffs.

Each seasonal snapshot comparison contains only one Q4 window,
so these findings cannot isolate a recurring seasonal effect.

### Monitoring implications

All six monitored features recorded PSI below 0.10 in September
2011. Despite this, the model overestimated average churn by
15.61 percentage points.

A production monitoring process should track feature distributions,
observed churn prevalence and probability calibration together.

### Supporting reports

- [Window-level PSI and KS](reports/drift_windows.csv)
- [Seasonal drift comparisons](reports/drift_seasons.csv)
- [Monthly transaction activity](reports/monthly_seasonality.csv)
- [Observed and predicted churn](reports/target_drift.csv)

## Stretch 3 — Profit uncertainty and break-even analysis

### Bootstrap confidence intervals

I generated 1,000 customer-level bootstrap samples from the
1,904 customers in the final test window, using random seed 42.

Each sample was drawn with replacement. All three targeting
policies were reapplied to the same resampled population with
the original $2,850 budget.

The 95% percentile confidence intervals use the 2.5th and
97.5th percentiles of the resulting profit distributions.

| Strategy | Original profit | Lower 95% | Upper 95% | Profitable resamples |
|---|---:|---:|---:|---:|
| Recency | -$1,184.86 | -$1,553.86 | -$819.37 | 0% |
| Churn risk | -$1,779.63 | -$1,946.69 | -$1,614.86 | 0% |
| Expected value | $3,321.46 | $1,700.01 | $5,530.92 | 100% |

Expected-value targeting remained profitable in all 1,000
customer resamples under the default campaign assumptions.

### Paired policy comparisons

Evaluating all policies on the same resamples allows direct
comparison of their financial outcomes.

| Comparison | Profit difference | Lower 95% | Upper 95% |
|---|---:|---:|---:|
| Expected value vs recency | $4,506.32 | $2,822.17 | $6,792.36 |
| Expected value vs churn risk | $5,101.09 | $3,493.86 | $7,310.64 |
| Churn risk vs recency | -$594.77 | -$979.32 | -$211.62 |

Expected-value targeting outperformed both alternatives in
every paired bootstrap resample.

These intervals describe customer sampling uncertainty conditional
on the fitted model, observed evaluation period and campaign
assumptions. They do not capture uncertainty in the causal
effectiveness of customer retention offers.

### Break-even analysis

I evaluated gross margins and save rates between 0% and 60%
in five-percentage-point increments, producing 169 scenarios
per strategy and 507 policy scenarios in total.

Customer selection was recalculated for each combination while
holding the budget and contact cost fixed.

The interactive application includes a heatmap for each policy.

### Fixed-selection break-even thresholds

| Strategy | Required save rate at 30% margin | Required margin at 25% save rate |
|---|---:|---:|
| Recency | 42.79% | 51.35% |
| Churn risk | 66.57% | 79.88% |
| Expected value | 11.55% | 13.85% |

The required save rate for a fixed customer selection is

```text
Total campaign expenditure /
(Gross margin × Historical spending of selected churners)
```

### Sensitivity to campaign effectiveness

The following table shows how expected-value targeting performs at different save rates, assuming a fixed gross margin of 30%, a contact cost of $15 and a campaign budget of $2,850.

| Save rate | Contacts | Net profit | ROI |
|---:|---:|---:|---:|
| 5% | 30 | -$189.33 | -42.07% |
| 10% | 127 | -$42.22 | -2.22% |
| 15% | 190 | $852.88 | 29.93% |
| 20% | 190 | $2,087.17 | 73.23% |
| **25%** | **190** | **$3,321.46** | **116.54%** |
| 30% | 190 | $4,555.75 | 159.85% |

At a 30% gross margin, the first profitable tested save rate for expected-value targeting was **15%**.

The analytical break-even threshold of **11.55%** holds the default customer selection fixed. The scenario grid allows customer selection to change and evaluates save rates in five-percentage-point increments.

When selection changes, increasing the assumed save rate can occasionally reduce simulated profit because additional customers become eligible for contact.

### Business implications

Customer resampling indicates that the expected-value strategy has a consistent advantage under the default campaign assumptions.

Campaign effectiveness remains uncertain. A randomised pilot with an untreated control group would help estimate incremental retained revenue before committing to a wider rollout.

### Supporting reports

- [Bootstrap confidence intervals](reports/bootstrap_summary.csv)
- [Bootstrap samples](reports/bootstrap_draws.csv)
- [Paired policy comparisons](reports/bootstrap_differences.csv)
- [Profit sensitivity grid](reports/profit_heatmap.csv)
- [Grid break-even results](reports/grid_break_even.csv)
- [Fixed-selection thresholds](reports/fixed_break_even.csv)


## Limitations

- The assumed save rate has not been established through a
  controlled retention experiment.
- Historical spending is an imperfect proxy for future customer value.
- The original transaction data use GBP. For the assignment simulation,
  one historical pound is treated as one scenario dollar without
  applying an exchange rate.
- Customer return matching is approximate.
- Missing customer identifiers limit the population represented
  by the model.
- Wholesale customers can disproportionately affect profit estimates.
- The dataset contains limited seasonal cycles.
- Churn represents 90-day inactivity rather than permanent departure.

## Running the application

Python 3.12 is used for development.

```bash
git clone https://github.com/ag-coder05/second-visit.git
cd second-visit
uv venv .venv --python 3.12
uv pip install -r requirements.txt
uv run --no-project python -m streamlit run app/main.py
```

The application uses precomputed predictions. Rebuilding the original
transaction dataset is unnecessary for running the interface.

## Reproducing the analysis

Activate the virtual environment and install the development dependencies.

```bash
uv pip install -r requirements-dev.txt
python -m src.download
python -m src.explore
python -m src.investigate
python -m src.clean
python -m src.returns
python -m src.features
python -m src.backtest
python -m src.late_returns
python -m src.model
python -m src.policies
python -m src.slices
python -m src.drift
python -m src.uncertainty
```

To run the tests:

```bash
python -m pytest -v
```

## Project structure

```text
app/                 Streamlit application and styling
src/                 Data processing and analytical pipeline
tests/               Leakage and campaign calculation tests
reports/             Data-quality and evaluation reports
results/             Precomputed predictions and campaign outputs
data/raw/            Downloaded source data, excluded from Git
data/processed/      Generated intermediate datasets, excluded from Git
```

## Dataset

Chen, D. (2012). Online Retail II [Dataset].
UCI Machine Learning Repository.

[Dataset and documentation](https://archive.ics.uci.edu/dataset/502/online+retail+ii)
· [DOI](https://doi.org/10.24432/C5CG6D)
· [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)