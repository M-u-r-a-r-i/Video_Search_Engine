# Reproducing search evaluation

Run from the repository root with the exact video matching the query dataset:

```sh
python benchmarks/run_benchmark.py path/to/sugars.mp4 benchmarks/sugars_queries.json
python benchmarks/run_benchmark.py path/to/universe.mp4 benchmarks/universe_queries.json --visual
```

The CLI defaults to `benchmarks/.cache`, separate from the application library.
Set `VIDEORAG_DATA_DIR` before launching if you intentionally want another cache.
Input files are fingerprinted in bounded chunks, rather than read into RAM whole.
Importing the benchmark module does not change the data-directory environment.

Record the commit, Python version, installed packages, hardware, model versions,
video file, dataset, and whether the index was reused with every published run.
The bundled datasets contain 42 and 34 queries. They are small evaluation sets,
not a broad measure of performance across languages or lecture styles.

## Metrics and denominators

- **On the second:** the first speech result lands within five seconds of the
  transcript answer timestamp, accounting for the one-second playback lead-in.
- **Right passage:** the first speech section contains an answer timestamp.
- **In top 5:** any returned speech section contains an answer timestamp.
- **Speech + visuals:** a speech timestamp hit or the first visual result landing
  in an annotated screen range, with three seconds of screen tolerance.
- **Picture queries:** the first visual result matches an annotated screen range.
- **Out of scope:** neither speech nor visual results contain a strong match.

Speech timestamp metrics include only queries with a matching transcript answer
phrase. Missing anchors are reported separately; they are not silently counted
as retrieval failures. A missing phrase can reflect transcription errors or
annotation mismatches and should be reviewed when interpreting results.

Combined metrics include queries with either a transcript anchor or, when visual
search is enabled, an annotated screen range. Thus a correct slide match still
counts when speech transcription misses a technical term. Queries with neither
form of ground truth are excluded from that denominator. A `0/0` metric means
there were no evaluable examples, not a zero-percent score.

Picture-only queries are omitted entirely from speech-only latency and accuracy
measurements. Empty datasets are rejected. The first applicable query is reported
separately as potentially including model loading; later-query mean latency is
reported as warm latency.

README accuracy tables are historical measurements. The restructuring did not
rerun the real-model benchmarks, and corrected denominator rules can change
reported fractions. Do not present the previous tables as fresh results.
