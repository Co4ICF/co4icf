import logging
from pathlib import Path

import torch as th
import hydra
from omegaconf import DictConfig, OmegaConf

from src.dnn.trainer_ar import TrainerAR
from src.dnn.train_utils import (
    build_ar_dataloaders,
    build_model,
    get_model_params,
    seed_everything,
)


logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)
@hydra.main(version_base=None, config_path="dnn/configs", config_name="ar")
def main(cfg: DictConfig):
    seed_everything(int(cfg.seed))
    th.backends.cudnn.benchmark = True

    logger.info("Hydra config:")
    logger.info(OmegaConf.to_yaml(cfg))

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    model_cfg: DictConfig = cfg.model
    init_ckpt: str | None = None

    if cfg.get("optim", {}).get("finetune", {}).get("enabled", False) and cfg.optim.finetune.get(
        "init_ckpt", None
    ) is not None:
        init_ckpt = str(cfg.optim.finetune.init_ckpt)
        new_ckpt_path = init_ckpt
        if Path(new_ckpt_path).is_file():
            new_cfg_path = Path(new_ckpt_path).parent / ".hydra" / "config.yaml"
        elif Path(new_ckpt_path).is_dir():
            new_cfg_path = Path(new_ckpt_path) / ".hydra" / "config.yaml"
        else:
            raise ValueError(f"Invalid checkpoint path: {new_ckpt_path}")
        model_cfg = DictConfig(OmegaConf.load(str(new_cfg_path))).model

    model = build_model(model_cfg)
    logger.info(f"Model: {model}")
    logger.info(f"Model parameters: {get_model_params(model)}")

    loss_lambdas = cfg.get("optim", {}).get("loss_lambdas", {})
    use_physics = (
        float(loss_lambdas.get("loss_m", 0)) > 0
        or float(loss_lambdas.get("loss_p", 0)) > 0
        or float(loss_lambdas.get("loss_E", 0)) > 0
    )
    if use_physics:
        logger.info("Physics loss enabled — dataset will return physics fields")

    train_loader, val_loader, _, _ = build_ar_dataloaders(
        cfg.data, cfg.dataloader, return_physics_fields=use_physics
    )

    trainer = TrainerAR(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        omega_args=cfg,
        init_ckpt=init_ckpt,
    )

    results = trainer.train()
    logger.info(f"Best val loss: {results['best_val_loss']:.6f}")
    return results


if __name__ == "__main__":
    main()
