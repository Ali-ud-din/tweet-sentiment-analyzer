# RNN vs LSTM - Malicious URL Detection

Deep Learning subject project comparing a SimpleRNN and an LSTM on character-level
malicious URL classification (benign / defacement / malware / phishing). Both models
run entirely in the browser (weights exported from the trained Keras models); no
server or build step needed.

- Dataset: Malicious URLs, 651,191 URLs (200,001 used for training, 65,120 test)
- Architecture: Embedding(97, 64, mask_zero=True) -> SimpleRNN(128) or LSTM(128) -> Dropout -> Dense(4, softmax)
- Input normalized in the browser (scheme + leading www. stripped); only real characters
  are processed, matching the masked padding used in training.
- Results (v3): SimpleRNN 76.00% test accuracy (macro F1 0.750), LSTM 86.33% (macro F1 0.860)
- Note: v1 scored 94.35% via a scheme/www prefix shortcut (https://www.google.com/ ->
  96.4% phishing). v3 removes it; lower accuracy, honest. LSTM stress test: google.com
  benign 94.2%, jazzcash.com.pk benign 65.3%, fake lookalikes phishing 93-95%.

## Deploy on Vercel (via GitHub)
1. Upload all files in this folder to the root of a GitHub repository
   (index.html must sit at the top level, not inside a subfolder).
2. On vercel.com: Add New -> Project -> Import the repository.
3. Framework preset: Other. No build command, no output directory change.
4. Click Deploy.

Educational use only - not a security product.
