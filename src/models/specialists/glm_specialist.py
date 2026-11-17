"""GLM / Zhipu AI sibling specialist module."""

from typing import List
from src.models.specialists._base_provider import BaseProviderSpecialist


class GLMSpecialist(BaseProviderSpecialist):
    """Deep module specialist for Zhipu AI GLM frontier models.

    Targets 2 sibling models:
    - glm-5.3
    - glm-5.3-flash
    """

    provider_name: str = "glm"
    target_models: List[str] = [
        "glm-5.3",
        "glm-5.3-flash",
    ]

    def __init__(
        self,
        C: float = 0.1,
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
