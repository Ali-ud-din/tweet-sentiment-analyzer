let model;
let tokenizer;
let labels;

const maxLen = 50;
const PADDING = 'post';   // must match pad_sequences(..., padding=...) used in training ('post' or 'pre')
let numWords = 20000;     // vocabulary size the model was trained with (read from tokenizer.json)

// Preprocessing Text Cleaning logic
function cleanText(text) {
    text = String(text).toLowerCase();
    text = text.replace(/https?:\/\/\S+|www\.\S+/g, ''); // URLs
    text = text.replace(/<.*?>/g, ''); // HTML
    text = text.replace(/@[A-Za-z0-9_]+/g, ''); // Mentions
    text = text.replace(/#[A-Za-z0-9_]+/g, ''); // Hashtags
    text = text.replace(/[!"#$%&()*+,-./:;<=>?@[\]^_`{|}~]/g, ''); // Punctuation
    text = text.replace(/\s+/g, ' ').trim(); // Redundant spaces
    return text;
}

// Pad / truncate to target length (same behaviour as Keras pad_sequences)
function padSequence(sequence, maxLen) {
    if (PADDING === 'pre') {
        const s = sequence.slice(-maxLen);
        return new Array(maxLen - s.length).fill(0).concat(s);
    }
    if (sequence.length > maxLen) return sequence.slice(0, maxLen);
    const padded = new Array(maxLen).fill(0);
    for (let i = 0; i < sequence.length; i++) padded[i] = sequence[i];
    return padded;
}

async function init() {
    const predictBtn = document.getElementById('predictBtn');
    try {
        // Load model
        model = await tf.loadLayersModel('./tfjs_model/model.json');

        // Load tokenizer word index config
        const tokenizerRes = await fetch('./tokenizer.json');
        const tokenizerData = await tokenizerRes.json();
        tokenizer = JSON.parse(tokenizerData.config.word_index);
        if (tokenizerData.config.num_words) numWords = tokenizerData.config.num_words;

        // Load output labels
        const labelsRes = await fetch('./labels.json');
        labels = await labelsRes.json();

        predictBtn.textContent = 'Analyze Sentiment';
        predictBtn.disabled = false;
    } catch (err) {
        console.error('Failed to load assets:', err);
        predictBtn.textContent = 'Initialization Failed';
    }
}

async function predict() {
    const tweetInput = document.getElementById('tweetInput').value;
    if (!tweetInput.trim()) return;

    const cleaned = cleanText(tweetInput);
    const words = cleaned.split(' ').filter(Boolean);

    // Tokenization. Words outside the trained vocabulary (index >= numWords) become OOV (1),
    // exactly like Keras texts_to_sequences with num_words set.
    const sequence = words.map(word => {
        const idx = tokenizer[word];
        return (idx !== undefined && idx < numWords) ? idx : 1;
    });

    const padded = padSequence(sequence, maxLen);

    // Run Inference
    const inputTensor = tf.tensor2d([padded], [1, maxLen]);
    const prediction = model.predict(inputTensor);
    const data = await prediction.data();

    // Get argmax index
    let maxIdx = 0;
    let maxVal = data[0];
    for (let i = 1; i < data.length; i++) {
        if (data[i] > maxVal) {
            maxVal = data[i];
            maxIdx = i;
        }
    }

    // Display Results
    const resultDiv = document.getElementById('result');
    const sentimentOutput = document.getElementById('sentimentOutput');
    const confidenceOutput = document.getElementById('confidenceOutput');

    const predictedLabel = labels[maxIdx];
    sentimentOutput.textContent = predictedLabel;
    confidenceOutput.textContent = `Confidence: ${(maxVal * 100).toFixed(2)}%`;

    // Color accents based on results
    if (predictedLabel === 'positive') {
        sentimentOutput.className = "text-3xl font-extrabold uppercase text-green-600";
    } else if (predictedLabel === 'negative') {
        sentimentOutput.className = "text-3xl font-extrabold uppercase text-red-600";
    } else {
        sentimentOutput.className = "text-3xl font-extrabold uppercase text-gray-500";
    }

    resultDiv.classList.remove('hidden');
    inputTensor.dispose();
    prediction.dispose();
}

document.getElementById('predictBtn').addEventListener('click', predict);
init();
