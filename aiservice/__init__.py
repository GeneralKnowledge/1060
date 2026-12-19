"""Shared AI service client for the 1060 projects (Broadcast, Research Workbench, BBW, ...). Standard library only.

Stage 1: profiles, readiness checks, OpenAI-compatible requests, structured output, tool calls, usage/error records.
Later (each verified against serve.py first): streaming, cancellation, Anthropic fallback. See aiservice/README.md.
"""
from .client import ModelClient, Reply
from .errors import KINDS as ERROR_KINDS
from .errors import AIServiceError
from .profiles import Profile, get_profile, load_profiles
from .readiness import check_ready
from .records import CallRecord, JsonlSink, Usage, read_records, summarise
from .structured import extract_json, validate
from .tools import (
           Tool,
           ToolCall,
           assistant_message,
           parse_tool_calls,
           tool_result_message,
)

__all__ = [
           "ERROR_KINDS",
           "AIServiceError",
           "CallRecord",
           "JsonlSink",
           "ModelClient",
           "Profile",
           "Reply",
           "Tool",
           "ToolCall",
           "Usage",
           "assistant_message",
           "check_ready",
           "extract_json",
           "get_profile",
           "load_profiles",
           "parse_tool_calls",
           "read_records",
           "summarise",
           "tool_result_message",
           "validate",
]
