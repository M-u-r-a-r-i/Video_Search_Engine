"""Retrieval and chunking defaults; scores and timing are unchanged."""

CHUNK_TARGET_SECONDS = 20.0   # grow a chunk until it covers about this much speech
CHUNK_MAX_SECONDS = 30.0      # ...but never beyond this
CANDIDATES = 25               # chunks passed from retrieval to the reranker
RRF_K = 60                    # reciprocal-rank-fusion constant
STRONG_SCORE = 1.5            # reranker logit at/above which a match is "strong"
MIN_SCORE = -6.0              # below this a chunk is unrelated and is dropped
LEAD_IN_SECONDS = 1.0         # jump slightly before the sentence starts
DEDUPE_SECONDS = 20.0         # results whose jump points are closer are merged
RELEVANT_SCORE = 0.0          # reranker logit at/above which a passage is "about" the query
EXPAND_ROUNDS = 3             # rounds of scoring neighbours to find a section's full extent
SECTION_BONUS = 1.0           # topic searches: rank boost per extra passage in a section (max 3)
TOPIC_MAX_WORDS = 3           # short non-question searches are treated as topics
TOPIC_START_MARGIN = 2.5      # topic jump = first sentence scoring within this of the best
EXPLAINED_MIN_SECONDS = 60.0  # a section this long is an explanation, shorter is a mention

VISUAL_CANDIDATES = 15        # OCR frames passed to the reranker
CLIP_MIN_SIMILARITY = 0.25    # CLIP cosine below this is never a match
CLIP_MIN_Z = 2.5              # ...and the frame must stand out from the rest of the video
CLIP_STRONG_Z = 4.5           # CLIP is overconfident on frames with look-alike words, so "strong" is rare
FRAME_LEAD_IN = 0.5
