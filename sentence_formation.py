import numpy as np
import pickle
import os

embedding_dim = 20
window_size = 2
learning_rate = 0.05
epochs = 500
model_path = "word_model_with_2_inp.pkl"
stop_words = {"a", "an", "the", "your", "my", "his", "her", "its", "our", "their", "to", "for", "on", "with"}
punctuation_tokens = {".", "!", "?"}
max_sentence_length = 500
np.random.seed(42)

with open('input.txt', 'r') as f:
    raw_text = f.read()

words = raw_text.lower().replace('.', ' .').replace('!', ' !').replace('?', ' ?').split()
print(len(words))
words=words[90000:100000]

if os.path.exists(model_path):
    with open(model_path, 'rb') as f:
        data = pickle.load(f)
        W1 = data['W1']
        W2 = data['W2']
        word_to_idx = data['word_to_idx']
        idx_to_word = data['idx_to_word']
        print("Loaded existing model.")
else:
    unique_words = sorted(set(words))
    word_to_idx = {w: i for i, w in enumerate(unique_words)}
    idx_to_word = {i: w for w, i in word_to_idx.items()}
    vocab_size = len(word_to_idx)
    W1 = np.random.randn(vocab_size, embedding_dim) * 0.1
    W2 = np.random.randn(embedding_dim * window_size, vocab_size) * 0.1
    print("Initialized new model.")

existing_vocab = set(word_to_idx.keys())
new_words = [w for w in words if w not in existing_vocab]

if new_words:
    print(f"Expanding vocab with {len(set(new_words))} new words.")
    for new_word in set(new_words):
        new_idx = len(word_to_idx)
        word_to_idx[new_word] = new_idx
        idx_to_word[new_idx] = new_word
    old_vocab_size = W1.shape[0]
    new_vocab_size = len(word_to_idx)
    W1_new = np.random.randn(new_vocab_size, embedding_dim) * 0.1
    W1_new[:old_vocab_size] = W1

    W2_new = np.random.randn(embedding_dim * window_size, new_vocab_size) * 0.1
    W2_new[:, :old_vocab_size] = W2

    W1 = W1_new
    W2 = W2_new

vocab_size = len(word_to_idx)

X, Y = [], []
for i in range(len(words) - window_size):
    context = words[i:i + window_size]
    target = words[i + window_size]
    if all(w in word_to_idx for w in context + [target]):
        X.append([word_to_idx[w] for w in context])
        Y.append(word_to_idx[target])

X = np.array(X)
Y = np.array(Y)

for epoch in range(epochs):
    total_loss = 0
    for i in range(len(X)):
        x_idx = X[i]
        y_idx = Y[i]
        h = W1[x_idx].flatten()
        z = np.dot(h, W2)
        z = z - np.max(z)
        y_hat = np.exp(z) / np.sum(np.exp(z))
        loss = -np.log(y_hat[y_idx] + 1e-9)
        total_loss += loss
        dz = y_hat
        dz[y_idx] -= 1
        dW2 = np.outer(h, dz)
        dh = np.dot(W2, dz).reshape(window_size, embedding_dim)
        for j in range(window_size):
            W1[x_idx[j]] -= learning_rate * dh[j]
        W2 -= learning_rate * dW2
    if epoch % 1 == 0:
        print(f"Epoch {epoch}, Loss: {total_loss:.4f}")

with open(model_path, 'wb') as f:
    pickle.dump({
        'W1': W1,
        'W2': W2,
        'word_to_idx': word_to_idx,
        'idx_to_word': idx_to_word
    }, f)
    print(f"Model saved to {model_path}")

def predict_next_word(context_words):
    if len(context_words) < window_size:
        context_words = ["the"] * (window_size - len(context_words)) + context_words  # padding
    else:
        context_words = context_words[-window_size:]  # truncate

    context_idx = [word_to_idx.get(w, -1) for w in context_words]
    if -1 in context_idx:
        return ""
    h = W1[context_idx].flatten()
    z = np.dot(h, W2)
    freqs = np.array([words.count(idx_to_word[i]) if idx_to_word[i] in words else 0 for i in range(vocab_size)])
    penalty = np.log(freqs + 1)
    z = z - penalty * 0.1
    z = z - np.max(z)
    y_hat = np.exp(z) / np.sum(np.exp(z))
    top_k = 3
    top_indices = np.argsort(y_hat)[-top_k:][::-1]
    top_probs = y_hat[top_indices]
    top_probs = top_probs / np.sum(top_probs)
    return np.random.choice([idx_to_word[i] for i in top_indices], p=top_probs)

while True:
    sentence = input("\nEnter words to predict the next word (or 'e' to exit): ").strip().lower()
    if sentence == 'e':
        break
    words_input = sentence.replace('.', '').split()
    if len(words_input) < 2:
        print("Please enter at least two words.")
        continue
    context = words_input[-window_size:]
    predicted = predict_next_word(context)
    print("Predicted next word:", predicted)

    cont = input("Would you like to generate a full sentence? (yes/no): ").strip().lower()
    if cont == 'yes':
        sentence = words_input[:]
        recent_context = sentence[-2:]
        word_count = {}
        generated = []
        while len(sentence) < max_sentence_length:
            next_word = predict_next_word(recent_context)
            if not next_word:
                break
            if word_count.get(next_word, 0) >= 2:
                break
            if next_word in stop_words and len(sentence) >= 4:
                break
            sentence.append(next_word)
            word_count[next_word] = word_count.get(next_word, 0) + 1
            recent_context = sentence[-2:]
            if next_word in punctuation_tokens:
                break
        output = " ".join(sentence)
        output = output[0].upper() + output[1:]
        if output[-1] not in punctuation_tokens:
            output += '.'
        print("Generated sentence:", output)
