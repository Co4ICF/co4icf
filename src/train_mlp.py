import os
import logging

from pathlib import Path

import torch as th
import torch.nn as nn

import hydra
from omegaconf import DictConfig, OmegaConf

from src.dnn.trainer_mlp import AttentionMLPTrainer, MLPTrainer, VanillaMLPTrainer, ResMLPTrainer, ConvMLPTrainer
from src.dnn.train_utils import seed_everything, get_model_params, build_model, build_nar_dataloaders
from src.dnn.losses import MSELossWithPhysics

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s'
)

logger = logging.getLogger(__name__)

@hydra.main(version_base=None, config_path="dnn/configs", config_name="nar")
def main(cfg: DictConfig):
    seed_everything(cfg.seed)

    logger.info("Hydra config:")
    logger.info(OmegaConf.to_yaml(cfg))
    device = th.device('cuda' if th.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")

    # High Priority: detect if finetune and change model_cfg

    model_cfg: DictConfig = cfg.model
    init_ckpt: str | None = None
    if cfg.optim.finetune.enabled and cfg.optim.finetune.init_ckpt is not None:
        init_ckpt = str(cfg.optim.finetune.init_ckpt)
        new_ckpt_path = init_ckpt
        new_cfg_path: str = None
        if Path(new_ckpt_path).is_file():
            new_cfg_path = Path(new_ckpt_path).parent / ".hydra" / "config.yaml"
        elif Path(new_ckpt_path).is_dir():
            new_cfg_path = Path(new_ckpt_path) / ".hydra" / "config.yaml"
        else:
            raise ValueError(f"Invalid checkpoint path: {new_ckpt_path}")
        model_cfg = DictConfig(OmegaConf.load(new_cfg_path)).model
    model = build_model(model_cfg)

    logger.info(f"Model: {model}")
    logger.info(f"Model parameters: {get_model_params(model)}")

    data_cfg: DictConfig = cfg.data
    dataloader_cfg: DictConfig = cfg.dataloader
    train_loader, val_loader, test_loader = build_nar_dataloaders(
        data_cfg=data_cfg,
        dl_cfg=dataloader_cfg
    )

    trainer: MLPTrainer = None
    match model_cfg.name.lower():
        case "mlp":
            trainer = VanillaMLPTrainer(
                model=model,
                criterion=MSELossWithPhysics(cfg),
                train_loader=train_loader,
                val_loader=val_loader,
                omega_args=cfg,
                init_ckpt=init_ckpt,
            )
        case "resmlp":
            trainer = ResMLPTrainer(
                model=model,
                criterion=MSELossWithPhysics(cfg),
                train_loader=train_loader,
                val_loader=val_loader,
                omega_args=cfg,
                init_ckpt=init_ckpt,
            )
        case "convmlp":
            trainer = ConvMLPTrainer(
                model=model,
                criterion=MSELossWithPhysics(cfg),
                train_loader=train_loader,
                val_loader=val_loader,
                omega_args=cfg,
                init_ckpt=init_ckpt,
            )
        case "attentionmlp":
            trainer = AttentionMLPTrainer(
                model=model,
                criterion=MSELossWithPhysics(cfg),
                train_loader=train_loader,
                val_loader=val_loader,
                omega_args=cfg,
                init_ckpt=init_ckpt,
            )
        case _:
            raise ValueError(f"Unknown model: {model_cfg.name}")
    
    results = trainer.train()
    logger.info(f"Best val loss: {results['best_val_loss']:.6f}")
    return results


if __name__ == "__main__":
    main()