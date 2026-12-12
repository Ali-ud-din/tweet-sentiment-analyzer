# RNN vs LSTM - Sentiment Analysis

Deep Learning subject project comparing a SimpleRNN and an LSTM on IMDB movie-review
sentiment classification, with identical setup for a fair comparison.

- Dataset: IMDB (25,000 train / 25,000 test), vocabulary 10,000, review length 200 tokens
- Architecture: Embedding(10000, 128) -> SimpleRNN(128) or LSTM(128) -> Dropout(0.5) -> Dense(1, sigmoid)
- Results: SimpleRNN 81.91% test accuracy, LSTM 86.48% test accuracy

## Run locally
```
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Streamlit Community Cloud
Upload `app.py`, `rnn_model.keras`, `lstm_model.keras`, `word_index.json`, `results.json`,
`requirements.txt` and `README.md` to the root of a GitHub repo, then create a new app on
share.streamlit.io with `app.py` as the main file.
