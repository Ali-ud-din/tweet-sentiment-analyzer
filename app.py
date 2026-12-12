"""RNN vs LSTM — Sentiment Analysis comparison app.

Deep Learning subject project: a SimpleRNN and an LSTM trained on the IMDB
movie-review dataset with identical setup, compared side by side.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

HERE = Path(__file__).parent
MAXLEN = 200
VOCAB = 10000

st.set_page_config(page_title="RNN vs LSTM · Sentiment Analysis", page_icon="🎬",
                   layout="wide", initial_sidebar_state="expanded")

# ------------------------------------------------------------------ style
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
html, body, .stApp, [class*="css"] {font-family:'Inter',sans-serif;}
#MainMenu, footer {visibility:hidden;}
header[data-testid="stHeader"] {background:transparent !important;}
.stApp {background: radial-gradient(900px 600px at 15% 10%, rgba(47,85,255,.35), transparent 60%),
        radial-gradient(900px 700px at 90% 90%, rgba(120,60,200,.30), transparent 60%), #070b16;
        background-attachment: fixed; color:#f1f4ff;}
section[data-testid="stSidebar"] {background: rgba(10,14,28,.78); backdrop-filter: blur(24px);
  border-right: 1px solid rgba(255,255,255,.12);}
.sb-brand {font-weight:800; font-size:1.25rem;}
.sb-sec {font-size:.76rem; letter-spacing:.13em; text-transform:uppercase; color:rgba(241,244,255,.62);
  margin:1.15rem 0 .45rem; font-weight:700;}
.sb-cfg {font-size:.87rem; line-height:1.55; color:rgba(241,244,255,.62);}
.sb-cfg b {color:#f1f4ff;}
.block-container {max-width:1180px; margin:1.4rem auto 2rem; padding:1.6rem 2.2rem 2rem !important;
  background:linear-gradient(180deg, rgba(40,48,68,.62), rgba(30,36,54,.58));
  border:1px solid rgba(255,255,255,.14); border-radius:40px;
  backdrop-filter: blur(40px) saturate(150%); box-shadow:0 40px 100px rgba(0,0,0,.55);}
.hero {background:linear-gradient(135deg, rgba(47,85,255,.38), rgba(109,139,255,.10));
  border:1px solid rgba(140,165,255,.35); border-radius:28px; padding:2rem 2.2rem; margin-bottom:1.4rem;}
.hero h1 {font-size:2.6rem; font-weight:800; margin:.4rem 0 .2rem;}
.hero h2 {font-size:1.3rem; font-weight:600; color:#6d8bff; margin:0 0 .6rem;}
.hero p {color:rgba(241,244,255,.75); max-width:760px; line-height:1.6;}
.pill {font-size:.72rem; letter-spacing:.14em; font-weight:700; padding:.35rem .8rem; border-radius:999px;
  background:rgba(255,255,255,.12); border:1px solid rgba(255,255,255,.2);}
.chips {margin-top:1rem; display:flex; gap:.5rem; flex-wrap:wrap;}
.chip {font-size:.82rem; font-weight:600; padding:.4rem .9rem; border-radius:999px;
  background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.18);}
.sec-label {font-size:.76rem; letter-spacing:.13em; text-transform:uppercase; color:#6d8bff; font-weight:700;}
.page-h {font-size:1.9rem; font-weight:800; margin:.2rem 0 1rem;}
.card {background:linear-gradient(160deg, rgba(255,255,255,.075), rgba(255,255,255,.025));
  border:1px solid rgba(255,255,255,.12); border-radius:22px; padding:1.3rem 1.4rem;}
.card .lbl {font-size:.8rem; letter-spacing:.1em; text-transform:uppercase; color:rgba(241,244,255,.62); font-weight:700;}
.card .val {font-size:2.2rem; font-weight:800; margin:.3rem 0;}
.bar {height:14px; border-radius:99px; background:rgba(255,255,255,.10); overflow:hidden; margin:.6rem 0;}
.bar > div {height:100%; border-radius:99px;}
.pos {color:#4ade80;} .neg {color:#f87171;}
.alert {border-radius:18px; padding:.8rem 1.1rem; margin:.8rem 0; font-size:.95rem;
  background:rgba(74,222,128,.12); border:1px solid rgba(74,222,128,.35);}
.alert.warn {background:rgba(251,191,36,.12); border-color:rgba(251,191,36,.4);}
.foot {text-align:center; color:rgba(241,244,255,.5); font-size:.85rem; margin-top:2rem;}
textarea {background:rgba(8,12,24,.55) !important; color:#f1f4ff !important; border-radius:16px !important;}
.stButton button {background:rgba(255,255,255,.08) !important; color:#f1f4ff !important;
  border:1px solid rgba(255,255,255,.20) !important; border-radius:14px !important; font-weight:600;}
.stButton button:hover {background:rgba(255,255,255,.16) !important; border-color:#6d8bff !important;}
.stButton button[kind="primary"] {background:linear-gradient(90deg,#2f55ff,#6d8bff) !important;
  color:#fff !important; border:none !important;}
section[data-testid="stSidebar"] label, section[data-testid="stSidebar"] p {color:#f1f4ff !important;}
.stTextArea label p {color:rgba(241,244,255,.75) !important;}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ data
@st.cache_resource(show_spinner="Loading models…")
def load_all():
    import tensorflow as tf
    rnn = tf.keras.models.load_model(HERE / "rnn_model.keras")
    lstm = tf.keras.models.load_model(HERE / "lstm_model.keras")
    word_index = json.loads((HERE / "word_index.json").read_text())
    results = json.loads((HERE / "results.json").read_text())
    return rnn, lstm, word_index, results

rnn_model, lstm_model, WORD_INDEX, RESULTS = load_all()
R, L = RESULTS["rnn"], RESULTS["lstm"]

def encode(text: str) -> np.ndarray:
    words = re.findall(r"[a-z0-9']+", text.lower())
    seq = [1] + [min(WORD_INDEX.get(w, 2), VOCAB - 1) for w in words]
    seq = seq[-MAXLEN:]
    return np.array([[0] * (MAXLEN - len(seq)) + seq], dtype=np.int32)

def predict(model, text: str) -> float:
    return float(model.predict(encode(text), verbose=0)[0][0])

# ------------------------------------------------------------------ sidebar
st.sidebar.markdown('<div class="sb-brand">RNN <span style="color:#6d8bff">vs</span> LSTM</div>'
                    '<div style="color:rgba(241,244,255,.62);font-size:.78rem;letter-spacing:.14em;'
                    'margin-top:.15rem">SENTIMENT ANALYSIS</div>', unsafe_allow_html=True)
with st.sidebar:
    st.markdown('<div class="sb-sec">Dashboard Navigation</div>', unsafe_allow_html=True)
    view = st.radio("Navigation", ["Compare Models", "Training Results", "About the Project"],
                    label_visibility="collapsed")
    st.markdown('<div class="sb-sec">Experiment Setup</div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-cfg">'
                '• <b>Dataset:</b> IMDB movie reviews<br>'
                '• <b>Train / Test:</b> 25,000 / 25,000<br>'
                '• <b>Vocabulary:</b> 10,000 words<br>'
                '• <b>Review length:</b> 200 tokens<br>'
                '• <b>Embedding:</b> 128 dimensions<br>'
                '• <b>Hidden units:</b> 128 (both)<br>'
                '• <b>Only difference:</b> recurrent layer</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Deep Learning subject project. Educational use only.")

# ------------------------------------------------------------------ hero
st.markdown(f"""
<div class="hero">
  <span class="pill">DEEP LEARNING PROJECT</span>
  <h1>RNN vs LSTM</h1>
  <h2>Sentiment Analysis on IMDB Movie Reviews</h2>
  <p>Two recurrent networks, one fair fight: identical data, vocabulary, embedding and training
  settings — only the recurrent layer differs. The LSTM reached <b>{L['test_accuracy']*100:.1f}%</b>
  test accuracy against the SimpleRNN's <b>{R['test_accuracy']*100:.1f}%</b>.</p>
  <div class="chips"><span class="chip">SimpleRNN</span><span class="chip">LSTM</span>
  <span class="chip">IMDB Dataset</span><span class="chip">Binary Classification</span>
  <span class="chip">TensorFlow / Keras</span></div>
</div>""", unsafe_allow_html=True)

EXAMPLES = {
    "😍 Glowing review": "This movie was absolutely wonderful, the acting was brilliant and I loved every minute of it.",
    "😖 Terrible review": "Terrible film. Boring plot, awful acting, a complete waste of two hours.",
    "🤔 Mixed review": "The visuals were stunning and the soundtrack beautiful, but the story dragged and the ending disappointed me.",
    "😐 Lukewarm review": "I wanted to like it, but the script was weak and the characters felt flat and unconvincing.",
}

def result_card(title, icon, prob, accent):
    label = "Positive 😊" if prob >= 0.5 else "Negative 😞"
    conf = prob * 100 if prob >= 0.5 else (1 - prob) * 100
    cls = "pos" if prob >= 0.5 else "neg"
    st.markdown(f"""
    <div class="card">
      <div class="lbl">{icon} {title}</div>
      <div class="val {cls}">{label}</div>
      <div>Confidence: <b>{conf:.1f}%</b> &nbsp;·&nbsp; P(positive) = {prob:.3f}</div>
      <div class="bar"><div style="width:{prob*100:.1f}%;background:{accent}"></div></div>
      <div style="display:flex;justify-content:space-between;font-size:.8rem;color:rgba(241,244,255,.55)">
        <span>0 · Negative</span><span>0.5</span><span>1 · Positive</span></div>
    </div>""", unsafe_allow_html=True)
    return label

# ------------------------------------------------------------------ compare
if view == "Compare Models":
    st.markdown('<div class="sec-label">LIVE COMPARISON</div>'
                '<div class="page-h">Try Both Models</div>', unsafe_allow_html=True)
    cols = st.columns(len(EXAMPLES))
    for col, (name, text) in zip(cols, EXAMPLES.items()):
        if col.button(name, width="stretch"):
            st.session_state["review"] = text
    review = st.text_area("Movie review", key="review", height=130,
                          placeholder="Type or paste a movie review here…")
    if st.button("🔍 Analyze with both models", type="primary", width="stretch"):
        if not review.strip():
            st.warning("Please enter a review first.")
        else:
            p_rnn = predict(rnn_model, review)
            p_lstm = predict(lstm_model, review)
            c1, c2 = st.columns(2, gap="large")
            with c1:
                lab_r = result_card("SimpleRNN", "🔁", p_rnn, "linear-gradient(90deg,#f59e0b,#fbbf24)")
            with c2:
                lab_l = result_card("LSTM", "🧠", p_lstm, "linear-gradient(90deg,#2f55ff,#6d8bff)")
            if lab_r == lab_l:
                st.markdown(f'<div class="alert">✅ Both models agree: <b>{lab_r}</b>. '
                            f'Confidence gap: {abs(p_rnn-p_lstm)*100:.1f} points.</div>',
                            unsafe_allow_html=True)
            else:
                st.markdown('<div class="alert warn">⚠️ The models <b>disagree</b> on this review — '
                            'exactly the kind of case where the LSTM\'s long-term memory usually wins.</div>',
                            unsafe_allow_html=True)

# ------------------------------------------------------------------ results
elif view == "Training Results":
    st.markdown('<div class="sec-label">EXPERIMENT OUTCOME</div>'
                '<div class="page-h">Training Results</div>', unsafe_allow_html=True)
    table = pd.DataFrame({
        "Metric": ["Test accuracy", "Balanced view (F1)", "Precision", "Recall", "Test loss",
                   "Parameters", "Epochs (early stopping)", "Training time (CPU)"],
        "SimpleRNN": [f"{R['test_accuracy']*100:.2f}%", f"{R['f1']:.3f}", f"{R['precision']:.3f}",
                      f"{R['recall']:.3f}", f"{R['test_loss']:.4f}", f"{R['params']:,}",
                      R["epochs_run"], f"{R['train_time_s']:.0f}s"],
        "LSTM": [f"{L['test_accuracy']*100:.2f}%", f"{L['f1']:.3f}", f"{L['precision']:.3f}",
                 f"{L['recall']:.3f}", f"{L['test_loss']:.4f}", f"{L['params']:,}",
                 L["epochs_run"], f"{L['train_time_s']:.0f}s"],
    })
    st.dataframe(table, hide_index=True, width="stretch")
    st.markdown(f'<div class="alert">🏆 <b>LSTM wins</b> by '
                f'{(L["test_accuracy"]-R["test_accuracy"])*100:.2f} accuracy points, at about '
                f'{L["train_time_s"]/R["train_time_s"]:.1f}× the training time.</div>',
                unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="large")
    epochs = range(1, len(R["history"]["val_accuracy"]) + 1)
    with c1:
        st.markdown("**Validation accuracy per epoch**")
        st.line_chart(pd.DataFrame({
            "SimpleRNN": R["history"]["val_accuracy"],
            "LSTM": L["history"]["val_accuracy"]}, index=list(epochs)))
    with c2:
        st.markdown("**Validation loss per epoch**")
        st.line_chart(pd.DataFrame({
            "SimpleRNN": R["history"]["val_loss"],
            "LSTM": L["history"]["val_loss"]}, index=list(epochs)))

    st.markdown("**Confusion counts (25,000 test reviews)**")
    conf = pd.DataFrame({
        "": ["True positives", "False positives", "False negatives (missed positives)", "True negatives"],
        "SimpleRNN": [R["confusion"]["tp"], R["confusion"]["fp"], R["confusion"]["fn"], R["confusion"]["tn"]],
        "LSTM": [L["confusion"]["tp"], L["confusion"]["fp"], L["confusion"]["fn"], L["confusion"]["tn"]],
    })
    st.dataframe(conf, hide_index=True, width="stretch")
    st.markdown('<div class="card"><div class="lbl">Reading the result</div>'
                '<p style="line-height:1.65;color:rgba(241,244,255,.8)">Both models overfit after '
                'epoch 2, so early stopping restored the best weights for each. The SimpleRNN\'s '
                'weakness is recall — it misses far more positive reviews — because gradients vanish '
                'over a 200-token sequence and early sentiment words are forgotten. The LSTM\'s cell '
                'state and gates preserve that context, which is exactly the advantage it was '
                'designed for.</p></div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ about
else:
    st.markdown('<div class="sec-label">PROJECT OVERVIEW</div>'
                '<div class="page-h">About the Project</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="card" style="margin-bottom:1rem"><div class="lbl">🔁 SimpleRNN</div>
    <p style="line-height:1.65;color:rgba(241,244,255,.8)">A vanilla recurrent network keeps a single
    hidden state that is overwritten at every word. Over long reviews the gradient vanishes during
    training, so the model effectively forgets the beginning of the review — fine for short text,
    weak for 200-token movie reviews.</p></div>
    <div class="card" style="margin-bottom:1rem"><div class="lbl">🧠 LSTM</div>
    <p style="line-height:1.65;color:rgba(241,244,255,.8)">A Long Short-Term Memory network adds a
    cell state with forget, input and output gates. The gates learn what to keep, what to add and
    what to reveal, so sentiment cues from early in the review survive to the final prediction.</p></div>
    <div class="card"><div class="lbl">🧪 Fair comparison</div>
    <p style="line-height:1.65;color:rgba(241,244,255,.8)">Both models share the IMDB dataset
    (25,000 train / 25,000 test), a 10,000-word vocabulary, 200-token reviews, a 128-dimensional
    embedding, 128 hidden units, dropout 0.5, Adam optimizer and early stopping. The recurrent
    layer is the only difference, so the accuracy gap is attributable to the architecture.</p></div>
    """, unsafe_allow_html=True)

st.markdown('<div class="foot">Deep Learning subject project — RNN vs LSTM sentiment analysis. '
            'Educational use only.</div>', unsafe_allow_html=True)
