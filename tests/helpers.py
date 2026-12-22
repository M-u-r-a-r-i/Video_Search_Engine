"""Deterministic model doubles and sample lecture data."""

import re
import numpy as np

VOCAB_DIM = 512


def _fake_embed(texts):
    """Hashed bag-of-words vectors: similar wording -> similar vectors."""
    out = np.zeros((len(texts), VOCAB_DIM), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in re.findall(r"\w+", t.lower()):
            out[i, sum((i + 1) * ord(c) for i, c in enumerate(w)) % VOCAB_DIM] += 1
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.where(norms == 0, 1, norms)


def _fake_rerank(query, texts):
    """Score = number of query words present (a crude stand-in for the cross-encoder)."""
    q = set(re.findall(r"\w+", query.lower()))
    return [float(len(q & set(re.findall(r"\w+", t.lower())))) * 2 - 1 for t in texts]


def _sentences(texts, seconds_each=6.0):
    return [{"start": i * seconds_each, "end": (i + 1) * seconds_each - 0.5, "text": t}
            for i, t in enumerate(texts)]


LECTURE = _sentences([
    "Welcome to today's lecture on optimisation.",
    "First we review linear algebra basics.",
    "Matrices can be multiplied when shapes agree.",
    "Now let us talk about gradient descent.",
    "Gradient descent takes small steps downhill along the gradient.",
    "The learning rate controls the step size.",
    "Next we cover Dijkstra's shortest path algorithm.",
    "It uses a priority queue of unvisited nodes.",
    "Finally the exam will be on the fourteenth of December.",
    "Thanks for listening.",
])


