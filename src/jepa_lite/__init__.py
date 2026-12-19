"""JEPA-Lite: Lightweight Joint Embedding Predictive Architecture in PyTorch."""

from jepa_lite.config import JEPAConfig, load_config
from jepa_lite.models.ema import EMAScheduler, update_ema
from jepa_lite.models.encoder import ViTEncoder
from jepa_lite.models.jepa import JEPAForwardOutput, JEPAModel
from jepa_lite.models.predictor import JEPAPredictor
from jepa_lite.version import __version__

__all__ = [
    "EMAScheduler",
    "JEPAConfig",
    "JEPAForwardOutput",
    "JEPAModel",
    "JEPAPredictor",
    "ViTEncoder",
    "__version__",
    "load_config",
    "update_ema",
]
