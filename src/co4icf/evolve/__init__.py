"""Co-evolving optimization module for ICF pulse design.

Provides:
- WaveformEnv: Gymnasium env for PPO-based waveform optimization
- CalibrationManager: sample -> MULTI -> finetune surrogate
- CalibrationCallback / WaveformWriterCallback: SB3 callbacks
"""

from src.co4icf.evolve.calibration import CalibrationManager
from src.co4icf.evolve.callbacks import CalibrationCallback, WaveformWriterCallback
from src.co4icf.evolve.env import WaveformEnv

__all__ = [
    "WaveformEnv",
    "CalibrationManager",
    "CalibrationCallback",
    "WaveformWriterCallback",
]
