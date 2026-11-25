"""Guardrails: PII redaction before any LLM call, and evidence wrapped as untrusted data.

Scope checks are the router's job; SQL and Cypher read-only enforcement lives with the
stores.
"""

from cardpilot.guardrails.pii import PIIType, Redaction, RedactionResult, find_pii, redact
from cardpilot.guardrails.wrap import DATA_PREAMBLE, DataBlock, neutralise, wrap_data, wrap_evidence

__all__ = [
    "DATA_PREAMBLE",
    "DataBlock",
    "PIIType",
    "Redaction",
    "RedactionResult",
    "find_pii",
    "neutralise",
    "redact",
    "wrap_data",
    "wrap_evidence",
]
