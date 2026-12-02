import re
import string
from collections import Counter
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import nltk
from nltk.tokenize import sent_tokenize, word_tokenize, RegexpTokenizer
from nltk.corpus import stopwords, wordnet
from nltk.stem import PorterStemmer, LancasterStemmer, RegexpStemmer, WordNetLemmatizer
from nltk import pos_tag, bigrams

nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)
nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)
nltk.download("omw-1.4", quiet=True)
nltk.download("averaged_perceptron_tagger", quiet=True)
nltk.download("averaged_perceptron_tagger_eng", quiet=True)

# Replace with the exact generate_dataset(), process_ticket() and TEST_LINES from UCS420_LA9_Starter.ipynb
roll_no = 102416002

TEST_LINES = [
    "Contact support@company.com or visit https://status.company.com/v2 for updates.",
    "Call +1-800-555-0199 or 9876543210; Wi-Fi state-of-the-art router v2.0.1 at 99.5% load.",
    "Server isn't responding after patch 14.2.3 on Admin_Node01!",
]

def generate_dataset(roll_no):
    import hashlib
    tickets = [
        "Ticket #101: Wi-Fi connection isn't working on floor 3. Signal strength dropped to 42.5% after firmware 2.0.1 update.",
        "Ticket #102: VPN client crashes with error 504. Contacted admin@corp.org and called 987-654-3210 for urgent reset.",
        "Ticket #103: Email synchronization delayed by 15.5 minutes on Outlook 365. Check https://mail.corp.org/status.",
        "Ticket #104: Printer queue stuck in state-of-the-art office wing. Restarting spooler service didn't resolve issue.",
        "Ticket #105: Laptop battery draining rapidly after OS upgrade 11.4.2. User reached out via helpdesk@tech.io.",
        "Ticket #106: Unable to access internal portal http://intranet.local:8080/login. Receiving SSL certificate warning.",
        "Ticket #107: Database backup failed at 02:30 AM. Disk utilization reached 98.7% on primary storage cluster.",
        "Ticket #108: New employee onboarding requires Slack, Jira, and GitHub access. Call +91-9812345678 for verification.",
        "Ticket #109: Audio driver malfunctioning during video conferences. Reinstalled Realtek driver version 6.0.92.",
        "Ticket #110: Firewall blocking outbound SSH connections on port 22. Security team reviewing policy rules.",
        "Ticket #111: Cloud storage sync client consuming 85.2% CPU. Downgrading to stable build 3.4.0 fixed latency.",
        "Ticket #112: Two-factor authentication tokens expiring prematurely. Users shouldn't experience repeated lockouts.",
    ]
    fp = hashlib.md5(str(roll_no).encode()).hexdigest()[:8]
    print("Fingerprint:", fp)
    return tickets, fp

def process_ticket(text):
    sw = set(stopwords.words("english"))
    punct = set(string.punctuation)
    sents = sent_tokenize(text)
    toks = word_tokenize(text)
    punct_toks = [t for t in toks if all(c in punct for c in t)]
    no_punct = [t for t in toks if t not in punct_toks]
    stop_toks = [t for t in no_punct if t.lower() in sw]
    final_toks = [t.lower() for t in no_punct if t.lower() not in sw]
    return {
        "sentences": sents,
        "tokens": toks,
        "punct_tokens": punct_toks,
        "non_punct_tokens": no_punct,
        "stop_tokens": stop_toks,
        "final_tokens": final_toks,
    }

tickets, fingerprint = generate_dataset(roll_no)


# Q1: Preprocessing
print("
--- Q1: Preprocessing ---")
processed = [process_ticket(t) for t in tickets]

rows = []
for i, p in enumerate(processed, 1):
    rows.append({
        "Ticket": f"Ticket_{i}",
        "Sentences": len(p["sentences"]),
        "Tokens": len(p["tokens"]),
        "Punctuation": len(p["punct_tokens"]),
        "Stopwords": len(p["stop_tokens"]),
        "Unique_Tokens": len(set(p["tokens"])),
        "Final_Tokens": len(p["final_tokens"]),
    })

df_q1 = pd.DataFrame(rows)
all_tokens_flat = [tok for p in processed for tok in p["tokens"]]
total_row = pd.DataFrame([{
    "Ticket": "Total",
    "Sentences": df_q1["Sentences"].sum(),
    "Tokens": df_q1["Tokens"].sum(),
    "Punctuation": df_q1["Punctuation"].sum(),
    "Stopwords": df_q1["Stopwords"].sum(),
    "Unique_Tokens": len(set(all_tokens_flat)),
    "Final_Tokens": df_q1["Final_Tokens"].sum(),
}])
df_q1 = pd.concat([df_q1, total_row], ignore_index=True)
print(df_q1.to_string(index=False))

print("
Selected Ticket (Ticket 1) Details:")
print("Tokens:", processed[0]["tokens"])
print("Punctuation tokens:", processed[0]["punct_tokens"])
print("Stopwords:", processed[0]["stop_tokens"])
print("Final tokens:", processed[0]["final_tokens"])


# Q2: Regex extraction and replacement
print("
--- Q2: Regex Extraction and Replacement ---")
def extract_patterns(text):
    words_gt5 = re.findall(r"[a-zA-Z]{6,}", text)
    nums = re.findall(r"\d+(?:\.\d+)*", text)
    cap_words = re.findall(r"[A-Z][a-zA-Z]*", text)
    vowel_words = re.findall(r"[aeiouAEIOU][a-zA-Z]*", text)
    return words_gt5, nums, cap_words, vowel_words

def clean_sensitive(text):
    text = re.sub(r"https?://[^\s<>"']+|www\.[^\s<>"']+", "<URL>", text)
    text = re.sub(r"[\w.%+-]+@[\w.-]+\.[a-zA-Z]{2,}", "<EMAIL>", text)
    text = re.sub(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}|\d{10})", "<PHONE>", text)
    return text

for idx, line in enumerate(TEST_LINES, 1):
    w5, num, cap, vow = extract_patterns(line)
    print(f"
TEST_LINE {idx}: {line}")
    print("  >5 letters:", w5)
    print("  Numbers/versions:", num)
    print("  Capitalized:", cap)
    print("  Starts with vowel:", vow)
    print("  Replaced:", clean_sensitive(line))

for idx, t in enumerate(tickets[:3], 1):
    w5, num, cap, vow = extract_patterns(t)
    print(f"
Ticket {idx} Replaced:", clean_sensitive(t))


# Q3: Custom tokenization
print("
--- Q3: Custom Tokenization ---")
pattern = (
    r"https?://[^\s<>"']+|www\.[^\s<>"']+"
    r"|[\w.%+-]+@[\w.-]+\.[a-zA-Z]{2,}"
    r"|(?:\+?\d{1,3}[-.\s])?(?:\(?\d{3}\)?[-.\s]\d{3}[-.\s]\d{4}|\d{10})"
    r"|\d+(?:\.\d+)+"
    r"|[a-zA-Z]+(?:'[a-zA-Z]+)+"
    r"|[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)+"
    r"|\w+"
    r"|[^\w\s]"
)
tok_custom = RegexpTokenizer(pattern)

def my_tokenize(text):
    return tok_custom.tokenize(text)

for i, line in enumerate(TEST_LINES, 1):
    print(f"
Line {i}:")
    print("  word_tokenize:", word_tokenize(line))
    print("  my_tokenize  :", my_tokenize(line))

ticket_my_tokens = [my_tokenize(t) for t in tickets]
print("
Ticket 1 comparison:")
print("  word_tokenize:", word_tokenize(tickets[0]))
print("  my_tokenize  :", ticket_my_tokens[0])


# Q4: Stemming and lemmatization
print("
--- Q4: Stemming and Lemmatization ---")
unique_final = list(dict.fromkeys(tok for p in processed for tok in p["final_tokens"] if tok.isalpha()))

porter = PorterStemmer()
lancaster = LancasterStemmer()
# Suffixes 'ing|ed|ly|s' chosen from words like working, draining, dropped, delayed, rapidly, connections
regexp_stem = RegexpStemmer(r"(ing|ed|ly|s)$", min=4)
lemmatizer = WordNetLemmatizer()

def get_wn_pos(tag):
    if tag.startswith("J"):
        return wordnet.ADJ
    if tag.startswith("V"):
        return wordnet.VERB
    if tag.startswith("N"):
        return wordnet.NOUN
    if tag.startswith("R"):
        return wordnet.ADV
    return wordnet.NOUN

pos_tags = pos_tag(unique_final)
diff_data = []

for word, tag in pos_tags:
    p_out = porter.stem(word)
    l_out = lancaster.stem(word)
    r_out = regexp_stem.stem(word)
    lem_out = lemmatizer.lemmatize(word, get_wn_pos(tag))

    if len({p_out, l_out, r_out, lem_out}) > 1:
        diff_data.append({
            "Word": word,
            "POS": tag,
            "Porter": p_out,
            "Lancaster": l_out,
            "Regexp": r_out,
            "Lemma": lem_out,
        })

df_q4 = pd.DataFrame(diff_data)
print(df_q4.to_string(index=False))


# Q5: Corpus statistics
print("
--- Q5: Corpus Statistics ---")
S1 = [tok for p in processed for tok in p["tokens"]]
S2 = [tok for p in processed for tok in p["non_punct_tokens"]]
S3 = [tok for p in processed for tok in p["final_tokens"]]
S4 = [porter.stem(tok) for tok in S3]

corpus_rows = []
for name, corp in [("S1", S1), ("S2", S2), ("S3", S3), ("S4", S4)]:
    tot = len(corp)
    uniq = len(set(corp))
    ttr = round(uniq / tot, 4) if tot else 0
    corpus_rows.append({"Set": name, "Total_Tokens": tot, "Unique_Tokens": uniq, "TTR": ttr})

print(pd.DataFrame(corpus_rows).to_string(index=False))

print("
Top 10 words in S1:", Counter(S1).most_common(10))
print("Top 10 words in S3:", Counter(S3).most_common(10))
print("
Top 5 bigrams in S1:", Counter(bigrams(S1)).most_common(5))
print("Top 5 bigrams in S3:", Counter(bigrams(S3)).most_common(5))

freqs = sorted(Counter(S3).values(), reverse=True)
ranks = np.arange(1, len(freqs) + 1)

plt.figure(figsize=(7, 4.5))
plt.plot(np.log(ranks), np.log(freqs), marker="o")
plt.xlabel("log(Rank)")
plt.ylabel("log(Frequency)")
plt.title("log(Rank) vs log(Frequency) for S3")
plt.grid(True)
plt.tight_layout()
plt.savefig("zipf_s3.png")
plt.close()


# Q6: Interpretation
print("
--- Q6: Interpretation ---")
print("""
(a) TTR increases from S1 to S3 because removing punctuation, lowercasing, and dropping repetitive stopwords cuts total token count heavily while keeping content words. From S3 to S4, Porter stemming merges inflected word forms into shared roots, reducing unique tokens while keeping total tokens constant, so TTR drops.

(b) For "isn't", word_tokenize() splits it into ['is', "n't"], whereas my_tokenize() keeps it as one token ["isn't"] because the regex explicitly matches apostrophe contractions.

(c) Lancaster stemmer reduces "malfunctioning" to "malfunct" and "policy" to "polic", over-truncating words into non-dictionary stems and merging unrelated meanings (like policy/police).

(d) For "blocking" (tagged VBG), POS-aware lemmatization produces the valid dictionary verb "block", whereas aggressive stemming on words like "service" or "malfunctioning" cuts them into incomplete fragments ("serv", "malfunct").
""")
