"""Seeded synthetic warehouse: users, cards held, merchants, transactions, statements, payments.

``cardpilot data synth`` writes ``data/processed/warehouse.duckdb`` (what the copilot reads) and
``data/processed/labels.duckdb`` (injected billing anomalies and generator assumptions; used
only for evaluation). The billing rules every clean statement satisfies are in
``cardpilot.synth.checks``; the catalog semantics both sides share are in ``cardpilot.synth.rules``.
"""
