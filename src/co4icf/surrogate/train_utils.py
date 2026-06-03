import logging
import random
from typing import Tuple

import numpy as np
import torch as th
import torch.nn as nn
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset, random_split

from src.co4icf.surrogate.dataset.dataset import JsonlDataset
from src.co4icf.surrogate.dataset.h5dataset import H5Dataset
from src.co4icf.surrogate.model.mlp import AttentionMLP, ConvMLP, ResMLP, VanillaMLP

logger = logging.getLogger(__name__)


def exists(obj):
    return obj is not None


def has_method(obj, method_name):
    return hasattr(obj, method_name) and callable(getattr(obj, method_name))


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)
    th.cuda.manual_seed(seed)
    th.cuda.manual_seed_all(seed)
    th.backends.cudnn.deterministic = True
    th.backends.cudnn.benchmark = False


def get_model_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def build_model(model_cfg: DictConfig) -> nn.Module:
    model_name = model_cfg.name
    match model_name.lower():
        case "mlp":
            model = VanillaMLP(
                input_dim=model_cfg.input_dim,
                output_dim=model_cfg.output_dim,
                hidden_dims=model_cfg.hidden_dims,
                norm=model_cfg.norm,
                dropout=model_cfg.dropout,
            )
        case "resmlp":
            model = ResMLP(
                input_dim=model_cfg.input_dim,
                output_dim=model_cfg.output_dim,
                hidden_dim=model_cfg.hidden_dim,
                hidden_layers=model_cfg.hidden_layers,
                norm=model_cfg.norm,
                dropout=model_cfg.dropout,
            )
        case "convmlp":
            model = ConvMLP(
                input_dim=model_cfg.input_dim,
                output_dim=model_cfg.output_dim,
                conv_chns=model_cfg.conv_chns,
                conv_layers=model_cfg.conv_layers,
                norm=model_cfg.norm,
                dropout=model_cfg.dropout,
                skip_conn=model_cfg.skip_conn,
            )
        case "attentionmlp":
            model = AttentionMLP(
                input_dim=model_cfg.input_dim,
                output_dim=model_cfg.output_dim,
                hidden_dim=model_cfg.hidden_dim,
                attn_layers=model_cfg.attn_layers,
                heads=model_cfg.heads,
                dim_head=model_cfg.dim_head,
                dropout=model_cfg.dropout,
                rope_time_tokens=model_cfg.rope_time_tokens,
                rope_theta=model_cfg.rope_theta,
            )
        case _:
            raise ValueError(f"Unknown model: {model_name}")
    return model


def build_nar_dataloaders(data_cfg: DictConfig, dl_cfg: DictConfig) -> Tuple[DataLoader, DataLoader, DataLoader]:
    database_path = data_cfg.database_path
    train_split = dl_cfg.train_split
    val_split = dl_cfg.val_split
    test_split = dl_cfg.test_split
    train_batch_size = dl_cfg.train_batch_size
    val_batch_size = dl_cfg.val_batch_size
    test_batch_size = dl_cfg.test_batch_size
    num_workers = dl_cfg.num_workers

    dataset_type = database_path.split(".")[-1]
    match dataset_type:
        case "jsonl":
            dataset: Dataset = JsonlDataset(
                jsonl_path=database_path,
                return_all_columns=True,
            )
        case "h5":
            dataset = H5Dataset(
                h5_path=database_path,
                target_quantities=list(data_cfg.get("target_quantities", [])) or None,
                return_all_columns=True,
            )
        case _:
            raise ValueError(f"Unknown dataset type: {dataset_type}")

    total_size = len(dataset)
    train_size = int(train_split * total_size)
    val_size = int(val_split * total_size)
    test_size = total_size - train_size - val_size

    logger.info(
        f"Split: train={train_size} ({train_split*100:.1f}%), "
        f"val={val_size} ({val_split*100:.1f}%), "
        f"test={test_size} ({test_split*100:.1f}%)"
    )

    train_dataset, val_dataset, test_dataset = random_split(dataset, [train_size, val_size, test_size])
    del dataset

    prefetch_factor = 4 if num_workers > 0 else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=prefetch_factor,
    )
    return train_loader, val_loader, test_loader
