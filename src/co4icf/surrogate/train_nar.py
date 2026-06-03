import logging
from pathlib import Path

import hydra
import torch as th
from omegaconf import DictConfig, OmegaConf

from src.co4icf.surrogate.losses import MSELossWithPhysics
from src.co4icf.surrogate.train_utils import build_model, build_nar_dataloaders, get_model_params, seed_everything
from src.co4icf.surrogate.trainer_mlp import (
    AttentionMLPTrainer,
    ConvMLPTrainer,
    MLPTrainer,
    ResMLPTrainer,
    VanillaMLPTrainer,
)

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="configs", config_name="nar")
def main(cfg: DictConfig):
    seed_everything(cfg.seed)

    logger.info("Hydra config:")
    logger.info(OmegaConf.to_yaml(cfg))
    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    model_cfg: DictConfig = cfg.model
    init_ckpt: str | None = None
    if cfg.optim.finetune.enabled and cfg.optim.finetune.init_ckpt is not None:
        init_ckpt = str(cfg.optim.finetune.init_ckpt)
        new_ckpt_path = Path(init_ckpt)
        if new_ckpt_path.is_file():
            new_cfg_path = new_ckpt_path.parent / ".hydra" / "config.yaml"
        elif new_ckpt_path.is_dir():
            new_cfg_path = new_ckpt_path / ".hydra" / "config.yaml"
        else:
            raise ValueError(f"Invalid checkpoint path: {new_ckpt_path}")
        model_cfg = DictConfig(OmegaConf.load(new_cfg_path)).model

    model = build_model(model_cfg)
    logger.info("Model: %s", model)
    logger.info("Model parameters: %s", get_model_params(model))

    train_loader, val_loader, _ = build_nar_dataloaders(data_cfg=cfg.data, dl_cfg=cfg.dataloader)

    trainer: MLPTrainer | None = None
    match model_cfg.name.lower():
        case "mlp":
            trainer = VanillaMLPTrainer(model, MSELossWithPhysics(cfg), train_loader, val_loader, cfg, init_ckpt)
        case "resmlp":
            trainer = ResMLPTrainer(model, MSELossWithPhysics(cfg), train_loader, val_loader, cfg, init_ckpt)
        case "convmlp":
            trainer = ConvMLPTrainer(model, MSELossWithPhysics(cfg), train_loader, val_loader, cfg, init_ckpt)
        case "attentionmlp":
            trainer = AttentionMLPTrainer(model, MSELossWithPhysics(cfg), train_loader, val_loader, cfg, init_ckpt)
        case _:
            raise ValueError(f"Unknown model: {model_cfg.name}")

    results = trainer.train()
    logger.info("Best val loss: %.6f", results["best_val_loss"])
    return results


if __name__ == "__main__":
    main()
