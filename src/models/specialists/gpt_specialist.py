"""GPT / OpenAI sibling specialist module."""

from typing import List
from src.models.specialists._base_provider import BaseProviderSpecialist


class GPTSpecialist(BaseProviderSpecialist):
    """Deep module specialist for OpenAI GPT frontier models.

    Targets 5 sibling models:
    - gpt-5.5
    - gpt-5.6-luna
    - gpt-5.6-sol
    - gpt-5.6-terra
    - gpt-6-astra
    """

    provider_name: str = "gpt"
    target_models: List[str] = [
        "gpt-5.5",
        "gpt-5.6-luna",
        "gpt-5.6-sol",
        "gpt-5.6-terra",
        "gpt-6-astra",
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
