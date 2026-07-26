"""Extract & trim the spaCy nl_core_news_lg vectors into a compact vector store.

Output:
  model/vocab.txt          one word per line, in frequency (rank) order
  model/vectors.f16.npy    float16, L2-normalized, shape (len(vocab), dim)

Vectors are stored L2-normalized so cosine similarity == dot product at query time.
"""
import os
import re
import sys
import numpy as np
import spacy

TARGET = int(sys.argv[1]) if len(sys.argv) > 1 else 150_000
# Dutch letters incl. common accented chars; allow internal hyphen/apostrophe.
WORD_RE = re.compile(r"^[a-zà-öø-ÿ][a-zà-öø-ÿ'’-]*[a-zà-öø-ÿ]$")

print(f"Loading spaCy model, target vocab = {TARGET} ...", flush=True)
nlp = spacy.load(
    "nl_core_news_lg",
    disable=["tagger", "parser", "ner", "lemmatizer",
             "attribute_ruler", "morphologizer", "tok2vec"],
)
vectors = nlp.vocab.vectors
data = np.asarray(vectors.data)          # (500000, 300) float32
strings = nlp.vocab.strings

# invert key2row -> row2key so we can walk rows in frequency order
row2key = {row: key for key, row in vectors.key2row.items()}

kept_words = []
kept_rows = []
seen = set()
n_rows = data.shape[0]
for row in range(n_rows):
    key = row2key.get(row)
    if key is None:
        continue
    try:
        word = strings[key]
    except KeyError:
        continue
    lw = word.lower().strip()
    if len(lw) < 2 or len(lw) > 30:
        continue
    if not WORD_RE.match(lw):
        continue
    if lw in seen:
        continue
    seen.add(lw)
    kept_words.append(lw)
    kept_rows.append(row)
    if len(kept_words) >= TARGET:
        break

print(f"Kept {len(kept_words)} words (scanned up to row {row}).", flush=True)

mat = data[kept_rows].astype(np.float32)
norms = np.linalg.norm(mat, axis=1, keepdims=True)
norms[norms == 0] = 1.0
mat = mat / norms
mat = mat.astype(np.float16)

os.makedirs("model", exist_ok=True)
np.save("model/vectors.f16.npy", mat)
with open("model/vocab.txt", "w", encoding="utf-8") as fh:
    fh.write("\n".join(kept_words))

import os
mb = os.path.getsize("model/vectors.f16.npy") / 1e6
print(f"Saved model/vectors.f16.npy ({mb:.1f} MB), dim={mat.shape[1]}")
print("Sample:", kept_words[:15])
