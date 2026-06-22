import os
import re
from collections import Counter

os.environ.setdefault("MPLCONFIGDIR", ".runtime/matplotlib")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

# Embedded dataset for standalone execution
reviews = [
    "This product is absolutely amazing! I love using it every single day.",
    "Terrible quality. It broke within two hours of opening. Waste of money.",
    "It is okay. Does the job, but nothing special or groundbreaking.",
    "Fantastic customer support and incredibly fast shipping! Highly recommend!",
    "Worst experience ever. Horrible customer service and defective item.",
]

POSITIVE_WORDS = {
    "amazing",
    "love",
    "fantastic",
    "highly",
    "recommend",
    "fast",
    "support",
    "okay",
}

NEGATIVE_WORDS = {
    "terrible",
    "broke",
    "waste",
    "worst",
    "horrible",
    "defective",
    "nothing",
}


def clean(text):
    text = str(text).lower()
    return re.sub(r"[^a-z0-9\s]", "", text)


def polarity_score(text):
    tokens = text.split()
    if not tokens:
        return 0.0

    positive_hits = sum(token in POSITIVE_WORDS for token in tokens)
    negative_hits = sum(token in NEGATIVE_WORDS for token in tokens)
    return (positive_hits - negative_hits) / len(tokens)


df = pd.DataFrame({"review": reviews}).dropna(subset=["review"])
df["clean_review"] = df["review"].apply(clean)

# Token frequency map extraction
words = " ".join(df["clean_review"]).split()
print("\n--- Key Word Token Frequency (Top 10) ---")
print(Counter(words).most_common(10))

# Evaluative semantic analysis
df["polarity"] = df["clean_review"].apply(polarity_score)
print("\n--- Distribution Metrics of Review Polarity ---")
print(df["polarity"].describe())

# Semantic density visualization
plt.figure(figsize=(6, 4))
plt.hist(df["polarity"], bins=5, edgecolor="black", color="skyblue")
plt.title("Semantic Polarity Index")
plt.xlabel("Polarity Rating (-1.0 Negative to +1.0 Positive)")
plt.ylabel("Document Volume")
plt.tight_layout()
plt.savefig("polarity_hist.png")
plt.close()

print(f"\nCalculated Ensemble Average Polarity: {df['polarity'].mean():.4f}")
