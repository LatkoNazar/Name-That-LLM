"""Candidate models (labels) and lab family mappings for Name That LLM."""

from typing import Dict, List

LABELS: List[str] = sorted([
    "claude-fable-5",
    "claude-opus-4-6",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "gemini-3.1-pro-preview",
    "gemini-3.6-flash",
    "gemini-3.7-flash",
    "gemini-3.8-flash",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.5",
    "gpt-5.6-luna",
    "gpt-5.6-sol",
    "gpt-5.6-terra",
    "gpt-6-astra",
    "kimi-k3",
    "qwen3.8-max",
])

NUM_CLASSES: int = len(LABELS)  # 18

LABEL_TO_ID: Dict[str, int] = {label: i for i, label in enumerate(LABELS)}
ID_TO_LABEL: Dict[int, str] = {i: label for i, label in enumerate(LABELS)}

_LAB_BY_PREFIX: Dict[str, str] = {
    "claude": "anthropic",
    "gemini": "google",
    "glm": "zai",
    "gpt": "openai",
    "kimi": "moonshot",
    "qwen": "qwen",
}

LAB_OF: Dict[str, str] = {
    model: next(lab for prefix, lab in _LAB_BY_PREFIX.items() if model.startswith(prefix))
    for model in LABELS
}

LAB_NAMES: Dict[str, str] = {
    "anthropic": "Anthropic",
    "google": "Google",
    "zai": "Zhipu AI",
    "openai": "OpenAI",
    "moonshot": "Moonshot AI",
    "qwen": "Qwen",
}

FAMILY_MEMBERS: Dict[str, List[str]] = {}
for m in LABELS:
    FAMILY_MEMBERS.setdefault(LAB_OF[m], []).append(m)
