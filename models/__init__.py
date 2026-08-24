"""Model catalogue.

Importing this package registers every model spec, including the deep-learning
architectures, so ``registry.models_for_task`` is complete from the first call.
"""

from models import registry  # noqa: F401  - populates the catalogue
from models import deep      # noqa: F401,E402  - adds the Deep Learning family
from models.registry import (  # noqa: F401
    ModelSpec,
    ParamSpec,
    all_models,
    families,
    get,
    models_for_task,
    recommended_models,
)

__all__ = [
    "ModelSpec",
    "ParamSpec",
    "all_models",
    "families",
    "get",
    "models_for_task",
    "recommended_models",
]
