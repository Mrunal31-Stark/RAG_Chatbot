"""Fast checks for the chunker. Run: python scripts/test_chunking.py"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils.chunking import CHUNK_SIZE, chunk_text, split_sentences  # noqa: E402

assert chunk_text("  ") == []
assert chunk_text("One. Two.") == ["One. Two."]
assert split_sentences("Pay is Rs. 500. See Dr. Rao.") == ["Pay is Rs. 500.", "See Dr. Rao."]

# No word is lost and no chunk is too long, whatever the sentence lengths are.
rng = random.Random(0)
for _ in range(300):
    count = 0
    sentences = []
    for _ in range(rng.randint(1, 25)):
        length = rng.choice([1, 3, 6, 15, 40, 78, 80, 200])
        sentences.append(" ".join(f"w{count + i}" for i in range(length)) + ".")
        count += length
    text = " ".join(sentences)
    chunks = chunk_text(text)
    assert set(" ".join(chunks).split()) == set(text.split())
    assert all(len(chunk.split()) <= CHUNK_SIZE for chunk in chunks)

# A heading stays with its section.
body = " ".join(["word"] * 60) + "."
chunks = chunk_text(f"{body} Exit policy. The notice period is {' '.join(['x'] * 30)}.")
assert chunks[0].endswith("word.") and chunks[1].startswith("Exit policy. The notice")

print("chunking checks passed")
