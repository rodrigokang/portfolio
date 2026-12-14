# Customer Value and Retention Dashboard

Part of *Data Science Across Domains*.

The Streamlit dashboard provides an interactive view of customer behaviour, estimated churn risk and economic value. It uses precomputed analytical results and allows users to explore segment profiles, review customer rankings and identify candidates for commercial review.

For installation, demonstration credentials, execution instructions, the analytical workflow and snapshot regeneration, see the [main project README](../README.md#explore-the-results).

## Dashboard overview

The **Executive Snapshot** summarises the customer base, scoring cohort, mean estimated churn probability and total constructed customer lifetime value (CLV). These indicators refer to the full published snapshots and are independent of the filters in the individual tabs.

| View | Filters | Commercial purpose |
|:---:|:---:|:---:|
| Customer Segmentation | Segment and normalised RFM score | Explore purchasing behaviour and segment composition. |
| Churn Prediction | Segment and churn risk band | Identify customers for retention review. |
| Customer Lifetime Value | Segment and sign of constructed CLV | Assess economic contribution and prioritise customer review. |

The sidebar identifies the historical reference dates. **Refresh data** clears the five-minute application cache, allowing updated CSV snapshots to be loaded. **Sign Out** ends the demonstration session. The login is intended for demonstration purposes, not production authentication.

## Customer Segmentation

This view combines segment profiles, a segment playbook, a strategy matrix, revenue concentration charts and a filtered customer table. The strategy matrix positions segments by average recency and historical expenditure, with bubble size representing customer count. Its reference lines are medians of the displayed segment averages, not validated decision thresholds.

| Indicator | Interpretation |
|:---:|:---:|
| Recency | Days since the last recorded purchase. |
| Frequency | Number of recorded orders. |
| Monetary | Historical customer expenditure. |
| Normalised RFM score | Relative behavioural ranking on a scale from 0 to 1. |
| Revenue share | Segment expenditure as a proportion of the selected population's expenditure. |

RFM scores support behavioural prioritisation within segments. Neither expenditure nor the RFM score measures customer profitability. The playbook suggests possible commercial actions rather than validated intervention policies.

## Churn Prediction

This view compares estimated churn probabilities with observed purchasing inactivity, examines risk concentration and provides a segment retention plan and a customer-level retention priority queue.

### Risk and spend exposure

| Risk band | Estimated one-year churn probability |
|:---:|:---:|
| Low | Below 40% |
| Medium | At least 40% and below 70% |
| High | At least 70% |

Spend exposure combines annualised historical expenditure with estimated churn risk:

```text
spend_exposure = (monetary / calibration_years) * churn_probability
```

It is an expenditure-based screening proxy, not a forecast of lost revenue or incremental campaign benefit.

Individual review tiers use the 75th percentile of spend exposure in the full scoring cohort as a fixed threshold.

| Review tier | Screening rule |
|:---:|:---:|
| High-risk review | High risk and exposure at or above the threshold. |
| Low-cost retention review | High risk and exposure below the threshold. |
| Value watchlist | Medium risk and exposure at or above the threshold. |
| Monitor | All remaining customers. |

The segment retention plan uses a separate exposure threshold calculated from the displayed segment totals. The priority queue ranks the selected customers by spend exposure and displays the first 25. Risk rank groups are recalculated within the selected population, with D1 representing the highest estimated risk. Comparisons with observed churn combine out-of-fold and held-out scores and are descriptive, not an independent model assessment.

## Customer Lifetime Value

This view examines constructed CLV through the value investment matrix, review tiers, value concentration charts, segment profiles and customer rankings. Constructed CLV is the primary economic indicator:

```text
constructed_clv = annual_profit * (1 - churn_probability)
                  / (segment_discount_rate + churn_probability)
```

Negative valuations are retained. No additional churn adjustment is applied because retention risk is already incorporated in the valuation.

Customer review tiers use the 75th percentile of positive constructed CLV in the full scoring cohort as the value threshold.

| Review tier | Screening rule |
|:---:|:---:|
| Review profitability | CLV is zero or negative. |
| Retention candidates | CLV meets the value threshold and churn probability is at least 40%. |
| Maintain high value | CLV meets the value threshold and churn probability is below 40%. |
| Low-cost retention review | Positive CLV below the value threshold and churn probability of at least 40%. |
| Standard lifecycle | All remaining customers. |

Value rank groups are recalculated within the selected population, with D1 representing the highest CLV. The customer ranking displays the first 50 customers by constructed CLV.

The separate **Regression experiment — model assessment** panel reports approximation performance on the full held-out test population, independently of the display filters. Regression predictions are not used for customer prioritisation.

## Interpretation and limitations

The dashboard presents historical analytical snapshots, not live operational forecasts. The RFM and scoring populations have different reference dates and are not combined into a single ranking.

Constructed CLV depends on standard product costs, constant annual profitability and retention, and heuristic discount rates. It has not been independently validated against realised future profit. The screening thresholds in the churn and CLV views are illustrative; campaign decisions would additionally require intervention costs and estimates of incremental retention effectiveness.

## Application structure

| Component | Responsibility |
|:---:|:---:|
| `app.py` | Streamlit layout, filters, indicators, review rules, visualisations and caching. |
| `auth_helpers.py` | Demonstration login and session management. |
| `export_snapshots.py` | Export validated analytical snapshots from PostgreSQL. |
| `utils/data_loader.py` | Load and validate snapshots and check consistency between churn and CLV. |
| `utils/charts.py` | Reusable Plotly visualisations. |
| `utils/formatters.py` | Numerical formatting and churn risk classification. |
| `ui/assets_loader.py` | Stylesheet loading. |
| `assets/styles.css` | Visual presentation. |
| `data/` | Published CSV snapshots consumed by the application. |
