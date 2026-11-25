"""Routers for the routed workflow (arms A5-A8): LLM, learned, keyword rules and oracle.

All implement :class:`cardpilot.router.base.Router`; the workflow (``cardpilot.agent.workflow``) is
the same for every arm, so arms A5-A8 differ only in the router.
"""

from cardpilot.router.base import RouteDecision, Router, complete_ranking

__all__ = ["RouteDecision", "Router", "complete_ranking"]
