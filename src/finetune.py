import os
import copy
import logging
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm, trange

import hydra
from omegaconf import DictConfig, OmegaConf

from src.dnn.dataset_exp import ExpDataset
from src.dnn.dataset import H5Dataset
from src.dnn.model.mlp import VanillaMLP
from src.dnn.model.resnet import ResMLP
from src.dnn.utils import WarmupCosineScheduler

import wandb

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(name)s] [%(levelname)s] %(message)s'
)
logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build_model(
    model_name: str,
    input_dim: int,
    output_dim: int,
    device: torch.device,
    **kwargs
) -> nn.Module:
    logger.info(f"Building {model_name} model: input_dim={input_dim}, output_dim={output_dim}")
    
    match model_name.lower():
        case "mlp":
            hidden_dims = kwargs.get('hidden_dims', [256, 512, 512, 512, 256])
            model = VanillaMLP(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dims=hidden_dims
            )
        case "resnet":
            hidden_dim = kwargs.get('hidden_dim', 256)
            num_blocks = kwargs.get('num_blocks', 20)
            model = ResMLP(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dim=hidden_dim,
                num_blocks=num_blocks
            )
        case _:
            raise ValueError(f"Unknown model: {model_name}")
    
    return model.to(device)


def load_pretrained_model(model: nn.Module, checkpoint_path: str, device: torch.device):
    logger.info(f"Loading pretrained model from: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}, "
                    f"best_val_loss={checkpoint.get('best_val_loss', 'unknown')}")
    else:
        model.load_state_dict(checkpoint)
        logger.info("Loaded model state dict directly")
    
    return model


def freeze_model_layers(model: nn.Module, finetune_mode: str, last_n: int = 1):
    """
    根据微调策略冻结模型层
    
    Parameters:
    -----------
    model : nn.Module
        模型
    finetune_mode : str
        微调模式: 'full', 'last_layer', 'last_n_layers'
    last_n : int
        当 mode='last_n_layers' 时，微调最后 n 个 block + fc_out
    
    Returns:
    --------
    trainable_params : int
        可训练参数数量
    """
    total_params = sum(p.numel() for p in model.parameters())
    
    if finetune_mode == 'full':
        # 全量微调：所有参数都可训练
        for param in model.parameters():
            param.requires_grad = True
        trainable_params = total_params
        logger.info(f"Finetune mode: full - all {trainable_params:,} parameters trainable")
        
    elif finetune_mode == 'last_layer':
        # 只微调最后一层 (fc_out)
        for param in model.parameters():
            param.requires_grad = False
        
        # 解冻 fc_out
        if hasattr(model, 'fc_out'):
            for param in model.fc_out.parameters():
                param.requires_grad = True
        
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Finetune mode: last_layer - {trainable_params:,}/{total_params:,} parameters trainable")
        
    elif finetune_mode == 'last_n_layers':
        # 微调最后 n 个 block + fc_out
        for param in model.parameters():
            param.requires_grad = False
        
        # 解冻 fc_out
        if hasattr(model, 'fc_out'):
            for param in model.fc_out.parameters():
                param.requires_grad = True
        
        # 解冻最后 n 个 block
        if hasattr(model, 'blocks'):
            num_blocks = len(model.blocks)
            start_idx = max(0, num_blocks - last_n)
            for i in range(start_idx, num_blocks):
                for param in model.blocks[i].parameters():
                    param.requires_grad = True
            logger.info(f"Unfreezing blocks {start_idx} to {num_blocks-1}")
        
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info(f"Finetune mode: last_n_layers (n={last_n}) - {trainable_params:,}/{total_params:,} parameters trainable")
    
    else:
        raise ValueError(f"Unknown finetune mode: {finetune_mode}")
    
    return trainable_params


def build_dataloaders(config: DictConfig, simu_scalers: dict = None):
    exp_path = config.data.exp_database_path
    if not os.path.isabs(exp_path):
        exp_path = str(PROJECT_ROOT / exp_path)
    
    # 是否使用原始通道数据进行数据增强
    use_raw_channels = config.data.get('use_raw_channels', False)
    
    logger.info(f"Loading experimental data from: {exp_path}")
    logger.info(f"Use raw channels for data augmentation: {use_raw_channels}")
    
    # 创建实验数据集（使用仿真数据的 scaler 保持一致性）
    dataset = ExpDataset(
        database_path=exp_path,
        scaler_from_simu=simu_scalers,
        use_raw_channels=use_raw_channels,
    )
    
    # 划分训练集和验证集
    total_size = len(dataset)
    train_size = int(config.dataloader.train_split * total_size)
    val_size = total_size - train_size
    
    logger.info(f"Dataset split: train={train_size}, val={val_size}")
    
    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.dataloader.train_batch_size,
        shuffle=True,
        num_workers=config.dataloader.num_workers,
        pin_memory=True,
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.dataloader.val_batch_size,
        shuffle=False,
        num_workers=config.dataloader.num_workers,
        pin_memory=True,
    )
    
    return train_loader, val_loader, dataset


def get_simu_scalers(config: DictConfig) -> dict:
    simu_path = config.data.simu_database_path
    if not os.path.isabs(simu_path):
        simu_path = str(PROJECT_ROOT / simu_path)
    
    logger.info(f"Loading simulation dataset for scalers: {simu_path}")
    
    simu_dataset = H5Dataset(database_path=simu_path)
    
    # 转换 scaler 格式
    scalers = {}
    if 'LPOWER' in simu_dataset.input_scalers:
        scalers['laser'] = simu_dataset.input_scalers['LPOWER']
    if 'TARGET' in simu_dataset.input_scalers:
        scalers['target'] = simu_dataset.input_scalers['TARGET']
    
    logger.info(f"Got scalers from simulation data: {list(scalers.keys())}")
    return scalers


def train_epoch(model, train_loader, optimizer, criterion, device, max_grad_norm=1.0):
    model.train()
    total_loss = 0.0
    num_batches = 0
    
    for batch in train_loader:
        laser = batch['laser_waveform'].to(device)
        target = batch['target_params'].to(device)
        labels = batch['exp_result'].to(device)  # [B, 2]
        
        # 拼接输入
        inputs = torch.cat([laser, target], dim=1)  # [B, 163]
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        
        # 梯度裁剪
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        
        optimizer.step()
        
        total_loss += loss.item()
        num_batches += 1
    
    return total_loss / num_batches


def validate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    num_batches = 0
    
    with torch.no_grad():
        for batch in val_loader:
            laser = batch['laser_waveform'].to(device)
            target = batch['target_params'].to(device)
            labels = batch['exp_result'].to(device)
            
            inputs = torch.cat([laser, target], dim=1)
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            
            total_loss += loss.item()
            num_batches += 1
    
    return total_loss / num_batches


def finetune(config: DictConfig):
    logger.info("Starting finetuning with config:")
    logger.info(OmegaConf.to_yaml(config))
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # 获取仿真数据的 scaler
    simu_scalers = get_simu_scalers(config)
    
    train_loader, val_loader, dataset = build_dataloaders(config, simu_scalers)
    
    model = build_model(
        model_name=config.model.name,
        input_dim=config.model.input_dim,
        output_dim=config.model.output_dim,
        device=device,
        hidden_dims=config.model.hidden_dims,
    )
    
    ckpt_path = config.pretrained.checkpoint_path
    if not os.path.isabs(ckpt_path):
        ckpt_path = str(PROJECT_ROOT / ckpt_path)
    model = load_pretrained_model(model, ckpt_path, device)
    
    # 根据微调策略冻结层
    finetune_cfg = config.get('finetune', {})
    finetune_mode = finetune_cfg.get('mode', 'full')
    last_n = finetune_cfg.get('last_n', 1)
    trainable_params = freeze_model_layers(model, finetune_mode, last_n)
    
    criterion = nn.MSELoss()
    
    optim_cfg = config.optim
    weight_decay = 0.0
    if optim_cfg.loss_lambdas.get('use_l2_decay', False):
        weight_decay = optim_cfg.loss_lambdas.get('l2_decay_loss', 0.0001)
    
    optimizer = optim.AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=optim_cfg.learning_rate,
        weight_decay=weight_decay
    )
    
    scheduler = WarmupCosineScheduler(
        optimizer,
        warmup_epochs=optim_cfg.num_warmup_updates,
        total_epochs=optim_cfg.epochs,
        min_lr=optim_cfg.start_lr,
        base_lr=optim_cfg.learning_rate,
    )
    
    output_dir = Path(config.exporter.out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    logging_cfg = config.get('logging', {})
    use_wandb = logging_cfg.get('backend') == 'wandb'
    if use_wandb:
        wandb_cfg = logging_cfg.get('wandb', {})
        wandb.init(
            project=wandb_cfg.get('project', 'ICF_ML'),
            name=wandb_cfg.get('wandb_run_name', f"finetune_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
            mode=wandb_cfg.get('mode', 'online'),
            notes=wandb_cfg.get('notes', ''),
        )
        wandb.config.update({
            'epochs': optim_cfg.epochs,
            'learning_rate': optim_cfg.learning_rate,
            'train_samples': len(train_loader.dataset),
            'val_samples': len(val_loader.dataset),
            'finetune_mode': finetune_mode,
            'trainable_params': trainable_params,
        })
    
    best_val_loss = float('inf')
    best_model_state = None
    patience_counter = 0
    patience = optim_cfg.patience
    
    pbar = trange(optim_cfg.epochs, desc="Finetuning", unit="epoch")
    
    for epoch in pbar:
        current_lr = optimizer.param_groups[0]['lr']
        
        train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
            max_grad_norm=optim_cfg.max_grad_norm
        )
        
        val_loss = validate(model, val_loader, criterion, device)
        
        scheduler.step()
        
        if use_wandb:
            wandb.log({
                'epoch': epoch + 1,
                'lr': current_lr,
                'train/loss': train_loss,
                'val/loss': val_loss,
            })
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
            
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': best_model_state,
                'best_val_loss': best_val_loss,
            }
            torch.save(checkpoint, output_dir / 'best_model.pth')
            logger.info(f"Saved best model at epoch {epoch+1}, val_loss={val_loss:.6f}")
        else:
            patience_counter += 1
        
        pbar.set_postfix({
            'train_loss': f'{train_loss:.6f}',
            'val_loss': f'{val_loss:.6f}',
            'best_val': f'{best_val_loss:.6f}',
            'lr': f'{current_lr:.2e}',
            'patience': f'{patience_counter}/{patience}'
        })
        
        if patience_counter >= patience:
            logger.info(f"Early stopping at epoch {epoch+1}")
            break
    
    pbar.close()
    
    if use_wandb:
        wandb.run.summary['best_val_loss'] = best_val_loss
        wandb.finish()
    
    logger.info("=" * 80)
    logger.info(f"Finetuning completed! Best val loss: {best_val_loss:.6f}")
    logger.info(f"Best model saved to: {output_dir / 'best_model.pth'}")
    logger.info("=" * 80)
    
    return {
        'best_val_loss': best_val_loss,
    }


@hydra.main(version_base=None, config_path="dnn/configs", config_name="finetune_last")
def main(cfg: DictConfig):
    return finetune(cfg)


if __name__ == "__main__":
    main()
