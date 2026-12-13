"""Adapters that turn an agent into something the eval graph can call once per turn."""

from agent_stress_eval.adapters.http import HttpTarget
from agent_stress_eval.adapters.langgraph import LangGraphTarget
from agent_stress_eval.adapters.protocol import TargetAgent
from agent_stress_eval.adapters.runnable import RunnableTarget
from agent_stress_eval.adapters.websocket import WebSocketTarget

__all__ = [
    "HttpTarget",
    "LangGraphTarget",
    "RunnableTarget",
    "TargetAgent",
    "WebSocketTarget",
]
