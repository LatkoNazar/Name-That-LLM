"""Gemini / Google sibling specialist module."""

from typing import List
from src.models.specialists._base_provider import BaseProviderSpecialist


class GeminiSpecialist(BaseProviderSpecialist):
    """Deep module specialist for Google Gemini frontier models.

    Targets 4 sibling models:
    - gemini-3.1-pro-preview
    - gemini-3.6-flash
    - gemini-3.7-flash
    - gemini-3.8-flash
    """

    provider_name: str = "gemini"
    target_models: List[str] = [
        "gemini-3.1-pro-preview",
        "gemini-3.6-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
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
