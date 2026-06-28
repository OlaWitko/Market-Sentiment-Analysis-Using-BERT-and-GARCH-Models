# Market Sentiment Analysis Using BERT and GARCH Models

**Master's thesis project** — AGH University of Krakow, Faculty of Management, 2025  
*Informatyka i Ekonometria (Computer Science and Econometrics)*

## Overview

This project empirically investigates whether incorporating sentiment information from financial news improves the modelling of stock price volatility for major technology companies. It combines **transformer-based NLP** (BERT and FinBERT) with **econometric volatility models** (GARCH-X) to test three research hypotheses:

1. Investor sentiment extracted from news has a statistically significant effect on the volatility of tech stock returns.
2. FinBERT (domain-specific) outperforms general BERT in explaining volatility through GARCH models.
3. Text-based sentiment adds informational value over classical sentiment measures (VIX, AAII).

**Key finding:** VIX dominates all sentiment approaches, reducing forecast RMSE by up to 75% during high-volatility periods. Text sentiment showed selective, context-dependent effects — primarily for Amazon. FinBERT did not consistently outperform general BERT.

---

## Data

### News data
- **Source:** [Polygon.io](https://polygon.io/) financial news API
- **Coverage:** May 2021 – December 2024, 61,801 news articles
- **Companies:** Apple (AAPL), Amazon (AMZN), Alphabet (GOOGL), Microsoft (MSFT)

### Stock prices
- **Source:** [Stooq.pl](https://stooq.pl/) — daily closing prices, converted to log returns

### Classical sentiment measures
- **VIX** (CBOE Volatility Index) — [CBOE](https://www.cboe.com/tradable_products/vix/)
- **AAII Bull-Bear Spread** — [AAII Sentiment Survey](https://www.aaii.com/sentimentsurvey)

### Processed dataset
The final modelling dataset (`final_dataset_weights_equal.csv`) contains daily observations per ticker with the following columns:

| Column | Description |
|---|---|
| `Data` | Trading date |
| `stopa_zwrotu` | Daily log return |
| `finbert_logit_pos` | FinBERT positive sentiment logit (3-day equal-weight window) |
| `finbert_logit_neg` | FinBERT negative sentiment logit |
| `bert_logit_pos` | BERT positive sentiment logit |
| `bert_logit_neg` | BERT negative sentiment logit |
| `news_count_avg` | Average number of news articles in window |
| `n_days_with_sentiment` | Days with available sentiment in window |

News published after 15:00 ET are assigned to the next trading day.

---

## Repository structure

```
├── data_collection/
│   └── polygonDane.ipynb          # Fetches and deduplicates news from Polygon.io API
│
├── sentiment_analysis/
│   └── BERT_2.ipynb               # Fine-tunes BERT and FinBERT on Financial PhraseBank,
│                                  # then annotates 61k news articles with sentiment probabilities
│
├── garch_modelling/
│   ├── garch_sentiment_analysis.ipynb   # Main GARCH-X models: benchmark, BERT, FinBERT (full period)
│   ├── GARCH2124.ipynb                  # GARCH-X models for high-volatility subperiod (2021–2022)
│   └── klasyczny_sentyment_ze_wszystkim.ipynb  # GARCH-X models with VIX and AAII
```

> **Note:** `data_collection/` and `sentiment_analysis/` notebooks are in Python. `garch_modelling/` notebooks run on an **R kernel** (via Google Colab or Jupyter with R installed).

---

## Methodology

### 1. Sentiment annotation
Both models assign three probabilities (positive / neutral / negative, summing to 1) to each article. These are aggregated into a **logit sentiment score**:

```
logit_pos = log(P(positive) / (P(negative) + P(neutral)))
logit_neg = log(P(negative) / (P(positive) + P(neutral)))
```

A 3-day equal-weight rolling window is applied before feeding scores into GARCH models.

### 2. GARCH-X modelling
The baseline GARCH(1,1) with skewed Student-t errors is extended to GARCH-X by adding sentiment as an exogenous variable in the variance equation:

```
σ²_t = α₀ + α₁ε²_{t-1} + β₁σ²_{t-1} + ξ·γ_t
```

Models are estimated in R using the `rugarch` package. Forecasting performance is evaluated on a held-out test set using RMSE and MAE against realized variance.

---

## Requirements

### Python (sentiment analysis & data collection)
```
transformers
datasets
torch
huggingface_hub
pandas
scikit-learn
matplotlib
requests
```
```bash
pip install transformers datasets torch huggingface_hub pandas scikit-learn matplotlib requests
```

### R (GARCH modelling)
```r
install.packages(c("rugarch", "ggplot2", "dplyr", "forecast",
                   "tseries", "PerformanceAnalytics", "zoo",
                   "FinTS", "readxl", "openxlsx", "gridExtra"))
```

---

## Results summary

| Period | Model | Avg. RMSE improvement vs. benchmark |
|---|---|---|
| Full (2021–2024) | BERT sentiment | Marginal (~1% for AMZN only) |
| Full (2021–2024) | VIX | 38–49% |
| High-volatility (2021–2022) | BERT/FinBERT sentiment | Inconsistent (−68% to +4%) |
| High-volatility (2021–2022) | VIX | **45–75%** |
| Both periods | AAII | Negative or zero contribution |

FinBERT did not show consistent superiority over general BERT. In several cases, BERT performed better — suggesting that domain specialisation may be offset by greater linguistic diversity in news content.
