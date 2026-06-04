# Bitcoin ML — Signature Method + Sentiment Analysis

Multi-modal Bitcoin price prediction combining **Signature Method** path signatures with **Twitter sentiment analysis** (GloVe + LSTM/GRU/RNN/Transformer).

## Results
| Model | MAPE |
|-------|------|
| XGBoost + Sentiment + Signature | **4.80%** |
| Lasso + Signature (baseline) | 6.35% |

- Data: yfinance daily (2022.03–2023.03)
- Sentiment: GloVe embeddings + 4-model comparison (best: Transformer, 78.2% acc)
- Features: 13-dim truncated path signatures + sentiment time series
- Validation: Walk-Forward (TimeSeriesSplit, n_splits=5)

## Files
- `contextual.ipynb` — Full analysis notebook
- `data/` — Includes preprocessed CSV, model weights, GloVe embeddings

## Data Sources
- BTC price: yfinance
- Tweets: scraped Twitter data
- GloVe: `glove.twitter.27B.100d.txt` (download from [Stanford NLP](https://nlp.stanford.edu/projects/glove/))
