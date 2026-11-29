"""Golden-set builders for the LLM-drafted and corpus-only question types.

``cardpilot golden draft --type T1|T4|T6`` writes ``evals/golden/v1/draft/{t1,t4,t6}.jsonl`` (kept)
and ``rejected_*.jsonl`` (for the H2 filter audit); ``cardpilot golden remap`` recomputes chunk
evidence ids from the verbatim quotes after re-chunking. Modules: :mod:`.corpus` (chunks,
verbatim search, BM25), :mod:`.draft` (candidates, post-checks, files), :mod:`.llm` (structured
calls, critic), :mod:`.t1`, :mod:`.t4`, :mod:`.t6` (builders), :mod:`.remap`, :mod:`.report`.
"""
