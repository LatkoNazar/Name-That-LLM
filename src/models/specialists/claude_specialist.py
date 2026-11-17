"""Claude / Anthropic sibling specialist module."""

from typing import List
from src.models.specialists._base_provider import BaseProviderSpecialist


class ClaudeSpecialist(BaseProviderSpecialist):
    """Deep module specialist for Anthropic Claude frontier models.

    Targets 5 sibling models:
    - claude-fable-5
    - claude-opus-4-6
    - claude-opus-4-8
    - claude-opus-5
    - claude-sonnet-5
    """

    provider_name: str = "claude"
    target_models: List[str] = [
        "claude-fable-5",
        "claude-opus-4-6",
        "claude-opus-4-8",
        "claude-opus-5",
        "claude-sonnet-5",
    ]

    def __init__(
        self,
        C: float = 0.05,
        max_iter: int = 1000,
        random_state: int = 42,
        use_svd: bool = True,
        svd_components: int = 32,
    ):
        super().__init__(
            C=C,
            max_iter=max_iter,
            random_state=random_state,
            use_svd=use_svd,
            svd_components=svd_components,
        )
