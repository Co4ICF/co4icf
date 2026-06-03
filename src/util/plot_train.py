import os
from pathlib import Path

import torch as th
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt

def plot_training_curves(train_losses, val_losses, learning_rates, out_dir):
    fig, axes = plt.figure(figsize=(12, 4))
    ax1 = axes[0]
    ax2 = ax1.twinx()
    
    epochs = range(1, len(train_losses) + 1)
    
    # 左侧y轴：loss
    ax1.plot(epochs, train_losses, 'b-', label='Train Loss')
    ax1.plot(epochs, val_losses, 'r-', label='Val Loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.legend(loc='upper left')
    
    # 右侧y轴：learning rate
    ax2.plot(epochs, learning_rates, 'g-', label='Learning Rate')
    ax2.set_ylabel('Learning Rate', color='g')
    ax2.tick_params(axis='y', labelcolor='g')
    ax2.legend(loc='upper right')
    
    plt.title('Training Curves')
    plt.tight_layout()

    return fig