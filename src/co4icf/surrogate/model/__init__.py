"""
Neural network model architectures for surrogate training.
"""

from src.co4icf.surrogate.model.mlp import AttentionMLP, ConvMLP, ResMLP, VanillaMLP
from src.co4icf.surrogate.model.modules import MLPBlock

__all__ = ["AttentionMLP", "ConvMLP", "ResMLP", "VanillaMLP", "MLPBlock"]
