import logging
from pathlib import Path

import hydra
import torch as th
from hydra.utils import get_original_cwd
from omegaconf import DictConfig, OmegaConf

from src.co4icf.vae.utils import build_dataloaders, build_model, get_model_params, seed_everything
from src.co4icf.vae.trainer import VAETrainer

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


@hydra.main(version_base=None, config_path="configs", config_name="vae")
def main(cfg: DictConfig):
    seed_everything(cfg.seed)

    logger.info("Hydra config:")
    logger.info(OmegaConf.to_yaml(cfg))

    # Resolve relative data paths against the original working directory
    # (Hydra changes cwd to the output dir)
    db_path = Path(cfg.data.database_path)
    if not db_path.is_absolute():
        cfg.data.database_path = str(Path(get_original_cwd()) / db_path)

    device = th.device("cuda" if th.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    model = build_model(cfg.model)
    logger.info("Model: %s", model)
    logger.info("Model parameters: %s", get_model_params(model))

    train_loader, val_loader, _ = build_dataloaders(data_cfg=cfg.data, dl_cfg=cfg.dataloader)

    trainer = VAETrainer(model, train_loader, val_loader, cfg)
    results = trainer.train()
    logger.info("Best val loss: %.6f", results["best_val_loss"])
    return results


if __name__ == "__main__":
    main()
