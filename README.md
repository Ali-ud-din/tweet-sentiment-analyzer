# RNN vs LSTM - Sentiment Analysis

Deep Learning subject project comparing a SimpleRNN and an LSTM on IMDB movie-review
sentiment classification. Both models run entirely in the browser (weights exported
from the trained Keras models); no server or build step needed.

- Dataset: IMDB (25,000 train / 25,000 test), vocabulary 10,000, review length 200 tokens
- Architecture: Embedding(10000, 128) -> SimpleRNN(128) or LSTM(128) -> Dropout(0.5) -> Dense(1, sigmoid)
- Results: SimpleRNN 81.91% test accuracy, LSTM 86.48% test accuracy

## Deploy on Vercel (via GitHub)
1. Upload all files in this folder to the root of a GitHub repository.
2. On vercel.com: Add New -> Project -> Import the repository.
3. Framework preset: Other. No build command, no output directory change.
4. Click Deploy.
