"""Modular provider specialists for Name That LLM."""

from src.models.specialists.claude_specialist import ClaudeSpecialist
from src.models.specialists.gpt_specialist import GPTSpecialist
from src.models.specialists.gemini_specialist import GeminiSpecialist
from src.models.specialists.glm_specialist import GLMSpecialist

__all__ = [
    "ClaudeSpecialist",
    "GPTSpecialist",
    "GeminiSpecialist",
    "GLMSpecialist",
]
