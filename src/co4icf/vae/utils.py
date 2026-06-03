import logging
import random
from typing import Tuple

import numpy as np
import torch as th
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, random_split

from src.co4icf.vae.dataset.h5dataset import VAEDataset

logger = logging.getLogger(__name__)


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    th.cuda.manual_seed_all(seed)
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False


def load_checkpoint_weights(model: nn.Module, ckpt_path: str, device: th.device) -> None:
    ckpt = th.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(ckpt, dict) and "model_state_dict" in ckpt:
        model.load_state_dict(ckpt["model_state_dict"])
    else:
        model.load_state_dict(ckpt)


def get_model_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_model(model_cfg: DictConfig) -> nn.Module:
    model_name = model_cfg.name
    match model_name.lower():
        case "vae":
            from src.co4icf.vae.model.vae import VAE
            return VAE(
                input_dim=model_cfg.input_dim,
                latent_dim=model_cfg.latent_dim,
                hidden_dims=tuple(model_cfg.hidden_dims),
                non_negative_decoder=model_cfg.get("non_negative_decoder", False),
            )
        case "convvae":
            from src.co4icf.vae.model.convvae import ConvVAE
            return ConvVAE(
                input_dim=model_cfg.input_dim,
                latent_dim=model_cfg.latent_dim,
                enc_channels=tuple(model_cfg.enc_channels),
                non_negative_decoder=model_cfg.get("non_negative_decoder", False),
            )
        case "swae":
            from src.co4icf.vae.model.swae import SWAE
            return SWAE(
                input_dim=model_cfg.input_dim,
                latent_dim=model_cfg.latent_dim,
                hidden_dims=tuple(model_cfg.hidden_dims),
                n_projections=model_cfg.get("n_projections", 128),
                non_negative_decoder=model_cfg.get("non_negative_decoder", False),
                activation=model_cfg.get("activation", "relu"),
                use_bn=model_cfg.get("use_bn", False),
                skip_connection=model_cfg.get("skip_connection", False),
            )
        case "convswae":
            from src.co4icf.vae.model.convswae import ConvSWAE
            return ConvSWAE(
                input_dim=model_cfg.input_dim,
                latent_dim=model_cfg.latent_dim,
                enc_channels=tuple(model_cfg.enc_channels),
                non_negative_decoder=model_cfg.get("non_negative_decoder", False),
            )
        case "tcvae":
            from src.co4icf.vae.model.tcvae import TCVAE
            return TCVAE(
                input_dim=model_cfg.input_dim,
                latent_dim=model_cfg.latent_dim,
                enc_channels=tuple(model_cfg.enc_channels),
                dec_hidden_dims=tuple(model_cfg.get("dec_hidden_dims", [256, 128])),
                decoder_type=model_cfg.get("decoder_type", "mlp"),
            )
        case _:
            raise ValueError(f"Unknown model: {model_name}")


def build_dataloaders(data_cfg: DictConfig, dl_cfg: DictConfig) -> Tuple[DataLoader, DataLoader, DataLoader]:
    dataset: Dataset = VAEDataset(
        h5_path=data_cfg.database_path,
        include_target=data_cfg.get("include_target", False),
    )

    total_size = len(dataset)
    train_size = int(dl_cfg.train_split * total_size)
    val_size = int(dl_cfg.val_split * total_size)
    test_size = total_size - train_size - val_size

    logger.info(
        f"Split: train={train_size} ({dl_cfg.train_split*100:.1f}%), "
        f"val={val_size} ({dl_cfg.val_split*100:.1f}%), "
        f"test={test_size} ({dl_cfg.test_split*100:.1f}%)"
    )

    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
    del dataset

    num_workers = dl_cfg.get("num_workers", 0)
    use_cuda = th.cuda.is_available()

    loader_kwargs: dict[str, Any] = {
        "num_workers": num_workers,
        "pin_memory": use_cuda,
        "persistent_workers": num_workers > 0,
        "prefetch_factor": 4 if num_workers > 0 else None,
    }

    train_loader = DataLoader(train_dataset, batch_size=dl_cfg.train_batch_size, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, batch_size=dl_cfg.val_batch_size, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, batch_size=dl_cfg.test_batch_size, shuffle=False, **loader_kwargs)
    return train_loader, val_loader, test_loader
