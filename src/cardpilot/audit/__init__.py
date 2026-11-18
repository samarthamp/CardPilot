"""Statement-audit engine: deterministic checks for hidden or wrong charges.

The engine reads the warehouse (`data/processed/warehouse.duckdb`), the card catalog
(`data/catalog/cards.yaml`) and the RBI Credit/Debit Card Directions 2025 ¶23, and writes its
findings to the warehouse's ``audit_findings`` table, which the copilot reads through SQL. It
never reads the generator's code or labels: ``cardpilot audit eval`` compares its findings with
``labels.duckdb`` only after the run.
"""
