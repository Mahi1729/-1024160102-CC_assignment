# Name: Mahi Singh
# Roll No: 1024160102
# UCS420 Cognitive Computing - Assignment 8 (Lab Assignment 10: NLP using Python-II)

import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from textblob import TextBlob
from wordcloud import WordCloud

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)


# Q1. Paragraph preprocessing, tokenization, and word frequency
print("=== Q1: Text Preprocessing & Frequency Distribution ===")
para = (
    "Formula One racing blends cutting-edge aerodynamics with split-second human reflexes on circuits around the globe. "
    "Engineers spend thousands of hours refining downforce, hybrid power units, and tire degradation models before every Grand Prix! "
    "During qualifying sessions, drivers push their cars to the absolute limit, shaving milliseconds off lap times. "
    "Weather changes, safety cars, and pit-stop strategies can completely transform a race within seconds. "
    "This combination of data analytics and high-speed precision makes motorsport endlessly fascinating to follow."
)

# 1. Lowercase and remove punctuation using re
clean_para = re.sub(r"[^\w\s]", "", para.lower())
print("Cleaned lowercase text:\n", clean_para)

# 2. Tokenize into sentences and words
sentences = sent_tokenize(para)
words_nltk = word_tokenize(clean_para)
print("\nSentence count:", len(sentences))

# 3. Compare split() vs word_tokenize()
sample_line = "Driver's pit-stop took 1.98s, isn't that record-breaking?"
print("\nComparison on:", sample_line)
print("Python split()       :", sample_line.split())
print("NLTK word_tokenize() :", word_tokenize(sample_line))
print("Difference: split() only breaks on whitespace and leaves punctuation attached (e.g., '1.98s,'), whereas word_tokenize() separates punctuation and splits contractions ('isn't' -> 'is', "n't").")

# 4. Remove stopwords
stop_words = set(stopwords.words("english"))
filtered_words = [w for w in words_nltk if w not in stop_words]

# 5. Word frequency distribution
freq_dist = nltk.FreqDist(filtered_words)
print("\nTop 10 frequent words (excluding stopwords):")
for word, count in freq_dist.most_common(10):
    print(f"  {word}: {count}")


# Q2. Regex alphabet extraction, Stemming vs Lemmatization
print("\n=== Q2: Stemming vs Lemmatization ===")
alpha_words = re.findall(r"\b[a-zA-Z]+\b", para.lower())
alpha_no_stop = [w for w in alpha_words if w not in stop_words]

porter = PorterStemmer()
lemmatizer = WordNetLemmatizer()

stemmed = [porter.stem(w) for w in alpha_no_stop]
lemmatized = [lemmatizer.lemmatize(w, pos="v") for w in alpha_no_stop]

comp_df = pd.DataFrame({
    "Original": alpha_no_stop,
    "Porter_Stem": stemmed,
    "WordNet_Lemma": lemmatized
}).drop_duplicates()

print(comp_df[comp_df["Porter_Stem"] != comp_df["WordNet_Lemma"]].head(15).to_string(index=False))
print("\nPreference: Stemming is faster and useful for search indexing where root matching matters; lemmatization is preferred for chatbots, sentiment, or NLP pipelines needing valid dictionary words.")


# Q3. CountVectorizer & TfidfVectorizer on 3 short texts
print("\n=== Q3: BoW and TF-IDF on 3 Short Texts ===")
docs = [
    "Wireless noise cancelling headphones deliver crisp bass and long battery life.",
    "The laptop keyboard feels comfortable, though battery backup drains quickly under heavy load.",
    "Smartphone camera captures sharp night photos with fast autofocus and bright display."
]

cv = CountVectorizer(stop_words="english")
bow_matrix = cv.fit_transform(docs)
print("BoW Shape:", bow_matrix.shape)
print(pd.DataFrame(bow_matrix.toarray(), columns=cv.get_feature_names_out()))

tfidf = TfidfVectorizer(stop_words="english")
tfidf_matrix = tfidf.fit_transform(docs)
feature_names = np.array(tfidf.get_feature_names_out())

print("\nTop 3 TF-IDF Keywords per Text:")
for i, row in enumerate(tfidf_matrix.toarray()):
    top_idx = row.argsort()[::-1][:3]
    top_kw = [(feature_names[j], round(row[j], 3)) for j in top_idx]
    print(f"  Text {i+1}: {top_kw}")


# Q4. Jaccard vs Cosine Similarity between two technologies
print("\n=== Q4: Jaccard vs Cosine Similarity ===")
tech1 = (
    "Artificial Intelligence enables machines to learn patterns from large datasets and make autonomous predictions. "
    "Deep neural networks power computer vision, speech recognition, and natural language understanding across industries. "
    "Models continuously improve accuracy as more training data and compute resources become available."
)
tech2 = (
    "Blockchain is a decentralized distributed ledger that records transactions across a peer-to-peer network securely. "
    "Cryptographic hashing ensures data immutability without relying on a central authority or intermediary. "
    "Smart contracts automatically execute agreements when predefined network conditions are verified."
)

def preprocess_tokens(text):
    tokens = word_tokenize(re.sub(r"[^a-zA-Z\s]", "", text.lower()))
    return [t for t in tokens if t not in stop_words]

t1_tokens = preprocess_tokens(tech1)
t2_tokens = preprocess_tokens(tech2)

set1, set2 = set(t1_tokens), set(t2_tokens)
jaccard_sim = len(set1 & set2) / len(set1 | set2)

vec = TfidfVectorizer(stop_words="english")
mat = vec.fit_transform([tech1, tech2])
cos_sim = cosine_similarity(mat[0:1], mat[1:2])[0][0]

print(f"Jaccard Similarity: {jaccard_sim:.4f}")
print(f"Cosine Similarity : {cos_sim:.4f}")
print("Analysis: Cosine similarity with TF-IDF gives better insight because it weights rare domain-specific terms rather than treating all overlapping words equally like Jaccard.")


# Q5. Sentiment Analysis & Word Cloud for Positive Reviews
print("\n=== Q5: Sentiment Analysis & Word Cloud ===")
reviews = [
    "This mechanical keyboard is super responsive, sturdy, and amazing for long coding sessions!",
    "Terrible customer support and the charger stopped working within two days of delivery.",
    "The package arrived on Tuesday and the color matches the product description.",
    "Absolutely love the display clarity and smooth performance of this tablet.",
    "Battery life is mediocre and the screen scratches way too easily."
]

positive_texts = []
for rev in reviews:
    blob = TextBlob(rev)
    pol = blob.sentiment.polarity
    subj = blob.sentiment.subjectivity
    label = "Positive" if pol > 0.1 else ("Negative" if pol < -0.1 else "Neutral")
    if label == "Positive":
        positive_texts.append(rev)
    print(f"[{label:8s}] Polarity={pol:+.2f}, Subjectivity={subj:.2f} -> {rev}")

if positive_texts:
    wc = WordCloud(width=600, height=300, background_color="white").generate(" ".join(positive_texts))
    plt.figure(figsize=(7, 3.5))
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.title("Positive Reviews Word Cloud")
    plt.tight_layout()
    plt.savefig("positive_reviews_wordcloud.png")
    plt.close()
    print("Saved word cloud to positive_reviews_wordcloud.png")


# Q6. Text Generation using Keras Tokenizer & LSTM
print("\n=== Q6: Text Generation with Keras LSTM ===")
try:
    import tensorflow as tf
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Embedding, LSTM, Dense

    tf.random.set_seed(42)
    np.random.seed(42)

    corpus_text = (
        "Cognitive computing systems analyze complex data and assist humans in making smarter decisions. "
        "Machine learning models discover hidden patterns from historical records and adapt over time. "
        "Natural language processing allows software to understand human queries and generate helpful replies. "
        "Computer vision enables machines to inspect images and detect objects with high precision. "
        "Together these intelligent technologies transform healthcare, education, finance, and everyday life."
    )

    tokenizer = Tokenizer()
    tokenizer.fit_on_texts([corpus_text])
    total_words = len(tokenizer.word_index) + 1

    input_sequences = []
    for line in corpus_text.split("."):
        token_list = tokenizer.texts_to_sequences([line])[0]
        for i in range(1, len(token_list)):
            input_sequences.append(token_list[: i + 1])

    max_seq_len = max(len(x) for x in input_sequences)
    input_sequences = np.array(pad_sequences(input_sequences, maxlen=max_seq_len, padding="pre"))

    X, y = input_sequences[:, :-1], tf.keras.utils.to_categorical(input_sequences[:, -1], num_classes=total_words)

    model = Sequential([
        Embedding(total_words, 16, input_length=max_seq_len - 1),
        LSTM(64),
        Dense(total_words, activation="softmax")
    ])
    model.compile(loss="categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
    model.fit(X, y, epochs=150, verbose=0)

    def generate_text(seed_word, next_words=8):
        result = seed_word
        for _ in range(next_words):
            token_list = tokenizer.texts_to_sequences([result])[0]
            token_list = pad_sequences([token_list], maxlen=max_seq_len - 1, padding="pre")
            predicted = np.argmax(model.predict(token_list, verbose=0), axis=-1)[0]
            for word, index in tokenizer.word_index.items():
                if index == predicted:
                    result += " " + word
                    break
        return result

    for seed in ["cognitive", "machine", "natural"]:
        print(f"Seed '{seed}': {generate_text(seed, next_words=7)}")

except ImportError:
    print("TensorFlow/Keras not installed in this environment. Install via: pip install tensorflow")
