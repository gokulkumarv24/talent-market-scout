"""Talent Market Scout Agent: a human-in-the-loop LangGraph agent that turns a hiring
request into an evidence-backed talent market brief."""

from .graph import build_graph

__all__ = ["build_graph"]
