import os
import logging
import random
import numpy as np

from typing import Tuple

import torch as th
import torch.nn as nn

from torch.utils.data import DataLoader, Dataset, random_split
from omegaconf import DictConfig

from src.dnn.dataset.dataset import JsonlDataset
from src.dnn.dataset.dataset_ar import JsonlDatasetAR
from src.dnn.model.mlp import VanillaMLP, ResMLP, ConvMLP, AttentionMLP
from src.dnn.model.ar_transformer import ARTransformer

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

def build_model(
    model_cfg: DictConfig
) -> nn.Module:
    """通用 NN Model Constructor"""
    model_name = model_cfg.name
    match model_name.lower():
        case "mlp":
            model = VanillaMLP(
                input_dim=model_cfg.input_dim,
                output_dim=model_cfg.output_dim,
                hidden_dims=model_cfg.hidden_dims,
                norm=model_cfg.norm,
                dropout=model_cfg.dropout
            )
        case "resmlp":
            model = ResMLP(
                input_dim=model_cfg.input_dim,
                output_dim=model_cfg.output_dim,
                hidden_dim=model_cfg.hidden_dim,
                hidden_layers=model_cfg.hidden_layers,
                norm=model_cfg.norm,
                dropout=model_cfg.dropout
            )
        case "convmlp":
            model = ConvMLP(
                input_dim=model_cfg.input_dim,
                output_dim=model_cfg.output_dim,
                conv_chns=model_cfg.conv_chns,
                conv_layers=model_cfg.conv_layers,
                norm=model_cfg.norm,
                dropout=model_cfg.dropout,
                skip_conn=model_cfg.skip_conn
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
                rope_theta=model_cfg.rope_theta
            )
        case "artransformer":
            max_len = model_cfg.get("context_size", None)
            model = ARTransformer(
                input_dim=model_cfg.input_dim,
                y_dim=model_cfg.y_dim,
                max_len=max_len,
                d_model=model_cfg.get("d_model", 256),
                nhead=model_cfg.get("nhead", 8),
                num_layers=model_cfg.get("num_layers", 6),
                dim_feedforward=model_cfg.get("dim_feedforward", 1024),
                dropout=model_cfg.get("dropout", 0.1),
                activation=model_cfg.get("activation", "gelu"),
            )
        case _:
            raise ValueError(f"Unknown model: {model_name}")
    return model

def build_nar_dataloaders(
    data_cfg: DictConfig,
    dl_cfg: DictConfig
) -> Tuple[DataLoader, DataLoader, DataLoader]:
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
            from src.dnn.dataset.h5dataset import H5Dataset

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

    logger.info(f"Split: train={train_size} ({train_split*100:.1f}%), "
                f"val={val_size} ({val_split*100:.1f}%), "
                f"test={test_size} ({test_split*100:.1f}%)")

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
    )
    # Release the reference to the full dataset so only the three subsets
    # (which internally hold a shared reference via Subset.dataset) remain.
    # This prevents an extra strong reference that would block GC.
    del dataset

    _pf = 4 if num_workers > 0 else None   # prefetch_factor

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=_pf,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=_pf,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
        persistent_workers=num_workers > 0,
        prefetch_factor=_pf,
    )
    return train_loader, val_loader, test_loader

def build_ar_dataloaders(
    data_cfg: DictConfig,
    dl_cfg: DictConfig,
    return_physics_fields: bool = False,
) -> Tuple[DataLoader, DataLoader, DataLoader, Dataset]:

    database_path = str(data_cfg.database_path)
    train_split = float(dl_cfg.train_split)
    val_split = float(dl_cfg.val_split)
    test_split = float(dl_cfg.test_split)
    train_batch_size = int(dl_cfg.train_batch_size)
    val_batch_size = int(dl_cfg.val_batch_size)
    test_batch_size = int(dl_cfg.test_batch_size)
    num_workers = int(dl_cfg.num_workers)

    tq = data_cfg.get("target_quantities", None)
    if tq is not None and len(list(tq)) == 0:
        tq = None
    target_quantities = list(tq) if tq is not None else None

    max_len = data_cfg.get("max_len", None)
    if max_len is None:
        max_len = 160
    max_len = int(max_len)

    window_len = data_cfg.get("window_len", None)
    if window_len is None:
        window_len = data_cfg.get("window_size", None)
    if window_len is not None:
        window_len = int(window_len)
    window_stride = data_cfg.get("window_stride", None)
    if window_stride is not None:
        window_stride = int(window_stride)

    dataset_type = database_path.split(".")[-1]
    match dataset_type:
        case "jsonl":
            dataset = JsonlDatasetAR(
                jsonl_path=database_path,
                target_quantities=target_quantities,
                max_len=max_len,
                window_len=window_len,
                window_stride=window_stride,
                return_physics_fields=return_physics_fields,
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

    train_dataset, val_dataset, test_dataset = random_split(
        dataset,
        [train_size, val_size, test_size],
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=train_batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None,
        drop_last=True,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=val_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=4 if num_workers > 0 else None,
    )

    return train_loader, val_loader, test_loader, dataset