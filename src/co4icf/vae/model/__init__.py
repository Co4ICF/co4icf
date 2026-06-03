"""VAE model architectures."""

from src.co4icf.vae.model.convvae import ConvVAE
from src.co4icf.vae.model.convswae import ConvSWAE
from src.co4icf.vae.model.swae import SWAE
from src.co4icf.vae.model.tcvae import TCVAE
from src.co4icf.vae.model.vae import VAE

__all__ = ["VAE", "ConvVAE", "SWAE", "ConvSWAE", "TCVAE"]
