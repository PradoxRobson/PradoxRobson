"""
Training Module for DWI Synthesis GAN Models.

Provides functionality to train GAN models on paired T1/T2 + DWI datasets.
Supports:
- Data loading and preprocessing
- Training loop with progress tracking
- Model checkpointing
- Loss monitoring (GAN, L1, SSIM)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
from pathlib import Path
import logging
from typing import Optional, Dict, List, Callable
import json
from datetime import datetime
import asyncio

logger = logging.getLogger(__name__)

# ===================== LOSS FUNCTIONS =====================

class SSIMLoss(nn.Module):
    """Structural Similarity Index Loss"""
    def __init__(self, window_size=11, sigma=1.5):
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.channel = 1
        self.window = self._create_window(window_size, self.channel)
        
    def _gaussian(self, window_size, sigma):
        gauss = torch.Tensor([
            np.exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2))
            for x in range(window_size)
        ])
        return gauss / gauss.sum()
    
    def _create_window(self, window_size, channel):
        _1D_window = self._gaussian(window_size, self.sigma).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window
    
    def forward(self, img1, img2):
        channel = img1.size(1)
        
        if channel != self.channel or self.window.data.type() != img1.data.type():
            self.window = self._create_window(self.window_size, channel).type_as(img1)
            self.channel = channel
        
        window = self.window.to(img1.device)
        
        mu1 = nn.functional.conv2d(img1, window, padding=self.window_size // 2, groups=channel)
        mu2 = nn.functional.conv2d(img2, window, padding=self.window_size // 2, groups=channel)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = nn.functional.conv2d(img1 * img1, window, padding=self.window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = nn.functional.conv2d(img2 * img2, window, padding=self.window_size // 2, groups=channel) - mu2_sq
        sigma12 = nn.functional.conv2d(img1 * img2, window, padding=self.window_size // 2, groups=channel) - mu1_mu2
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        return 1 - ssim_map.mean()


class CombinedLoss(nn.Module):
    """Combined loss: L1 + SSIM + Adversarial"""
    def __init__(self, lambda_l1=100.0, lambda_ssim=10.0, lambda_adv=1.0):
        super().__init__()
        self.l1_loss = nn.L1Loss()
        self.ssim_loss = SSIMLoss()
        self.bce_loss = nn.BCEWithLogitsLoss()
        self.lambda_l1 = lambda_l1
        self.lambda_ssim = lambda_ssim
        self.lambda_adv = lambda_adv
    
    def forward(self, fake, real, disc_fake=None):
        l1 = self.l1_loss(fake, real)
        ssim = self.ssim_loss(fake, real)
        
        total = self.lambda_l1 * l1 + self.lambda_ssim * ssim
        
        if disc_fake is not None:
            adv = self.bce_loss(disc_fake, torch.ones_like(disc_fake))
            total += self.lambda_adv * adv
        
        return total, {'l1': l1.item(), 'ssim': ssim.item()}


# ===================== DATASET =====================

class DWIPairedDataset(Dataset):
    """
    Dataset for paired T1/T2 + DWI training data.
    
    Expected structure:
    - t1_volume: numpy array (N, H, W)
    - t2_volume: numpy array (N, H, W)
    - dwi_volumes: dict of {b_value: numpy array (N, H, W)}
    """
    def __init__(self, t1_volume: np.ndarray, t2_volume: np.ndarray, 
                 dwi_volumes: Dict[int, np.ndarray], b_values: List[int]):
        self.t1 = t1_volume.astype(np.float32) / 255.0
        self.t2 = t2_volume.astype(np.float32) / 255.0
        self.dwi = {bv: vol.astype(np.float32) / 255.0 for bv, vol in dwi_volumes.items()}
        self.b_values = b_values
        self.n_slices = t1_volume.shape[0]
        
    def __len__(self):
        return self.n_slices * len(self.b_values)
    
    def __getitem__(self, idx):
        slice_idx = idx // len(self.b_values)
        b_idx = idx % len(self.b_values)
        b_value = self.b_values[b_idx]
        
        t1_slice = torch.from_numpy(self.t1[slice_idx]).unsqueeze(0)
        t2_slice = torch.from_numpy(self.t2[slice_idx]).unsqueeze(0)
        dwi_slice = torch.from_numpy(self.dwi[b_value][slice_idx]).unsqueeze(0)
        b_tensor = torch.tensor([b_value], dtype=torch.float32)
        
        input_tensor = torch.cat([t1_slice, t2_slice], dim=0)
        
        return input_tensor, dwi_slice, b_tensor


# ===================== TRAINER =====================

class GANTrainer:
    """
    Trainer class for DWI synthesis GAN models.
    """
    def __init__(
        self,
        generator: nn.Module,
        discriminator: nn.Module,
        device: str = 'cpu',
        lr_g: float = 0.0002,
        lr_d: float = 0.0002,
        beta1: float = 0.5,
        beta2: float = 0.999
    ):
        self.device = device
        self.generator = generator.to(device)
        self.discriminator = discriminator.to(device)
        
        self.opt_g = optim.Adam(self.generator.parameters(), lr=lr_g, betas=(beta1, beta2))
        self.opt_d = optim.Adam(self.discriminator.parameters(), lr=lr_d, betas=(beta1, beta2))
        
        self.criterion_g = CombinedLoss()
        self.criterion_d = nn.BCEWithLogitsLoss()
        
        self.history = {
            'g_loss': [],
            'd_loss': [],
            'l1_loss': [],
            'ssim_loss': []
        }
    
    def train_step(self, input_batch, real_dwi, b_values):
        """Single training step"""
        input_batch = input_batch.to(self.device)
        real_dwi = real_dwi.to(self.device)
        b_values = b_values.to(self.device)
        
        # Train Discriminator
        self.opt_d.zero_grad()
        
        fake_dwi = self.generator(input_batch, b_values)
        
        # Real loss
        real_input = torch.cat([input_batch, real_dwi], dim=1)
        pred_real = self.discriminator(real_input)
        loss_d_real = self.criterion_d(pred_real, torch.ones_like(pred_real))
        
        # Fake loss
        fake_input = torch.cat([input_batch, fake_dwi.detach()], dim=1)
        pred_fake = self.discriminator(fake_input)
        loss_d_fake = self.criterion_d(pred_fake, torch.zeros_like(pred_fake))
        
        loss_d = (loss_d_real + loss_d_fake) * 0.5
        loss_d.backward()
        self.opt_d.step()
        
        # Train Generator
        self.opt_g.zero_grad()
        
        fake_input = torch.cat([input_batch, fake_dwi], dim=1)
        pred_fake = self.discriminator(fake_input)
        
        loss_g, losses = self.criterion_g(fake_dwi, real_dwi, pred_fake)
        loss_g.backward()
        self.opt_g.step()
        
        return {
            'd_loss': loss_d.item(),
            'g_loss': loss_g.item(),
            'l1_loss': losses['l1'],
            'ssim_loss': losses['ssim']
        }
    
    def train_epoch(self, dataloader, epoch: int, callback: Optional[Callable] = None):
        """Train for one epoch"""
        self.generator.train()
        self.discriminator.train()
        
        epoch_losses = {'d_loss': 0, 'g_loss': 0, 'l1_loss': 0, 'ssim_loss': 0}
        n_batches = len(dataloader)
        
        for batch_idx, (input_batch, real_dwi, b_values) in enumerate(dataloader):
            losses = self.train_step(input_batch, real_dwi, b_values)
            
            for k, v in losses.items():
                epoch_losses[k] += v
            
            if callback:
                progress = (batch_idx + 1) / n_batches * 100
                callback(epoch, batch_idx, n_batches, losses, progress)
        
        # Average losses
        for k in epoch_losses:
            epoch_losses[k] /= n_batches
            self.history[k].append(epoch_losses[k])
        
        return epoch_losses
    
    def save_checkpoint(self, path: Path, epoch: int):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_g_state_dict': self.opt_g.state_dict(),
            'optimizer_d_state_dict': self.opt_d.state_dict(),
            'history': self.history
        }
        torch.save(checkpoint, path)
        logger.info(f"Saved checkpoint to {path}")
    
    def load_checkpoint(self, path: Path):
        """Load model checkpoint"""
        checkpoint = torch.load(path, map_location=self.device)
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.opt_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
        self.opt_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
        self.history = checkpoint.get('history', self.history)
        return checkpoint['epoch']


# ===================== TRAINING JOB =====================

class TrainingJob:
    """
    Manages a training job with progress tracking and persistence.
    """
    def __init__(self, job_id: str, model_id: str, epochs: int, batch_size: int = 4):
        self.job_id = job_id
        self.model_id = model_id
        self.epochs = epochs
        self.batch_size = batch_size
        self.current_epoch = 0
        self.progress = 0.0
        self.status = 'pending'
        self.losses = {}
        self.created_at = datetime.now()
        self.error_message = None
    
    def to_dict(self):
        return {
            'job_id': self.job_id,
            'model_id': self.model_id,
            'epochs': self.epochs,
            'batch_size': self.batch_size,
            'current_epoch': self.current_epoch,
            'progress': self.progress,
            'status': self.status,
            'losses': self.losses,
            'created_at': self.created_at.isoformat(),
            'error_message': self.error_message
        }


async def run_training_job(
    job: TrainingJob,
    t1_volume: np.ndarray,
    t2_volume: np.ndarray,
    dwi_volumes: Dict[int, np.ndarray],
    b_values: List[int],
    weights_dir: Path,
    progress_callback: Optional[Callable] = None
):
    """
    Run a training job asynchronously.
    """
    from gan_models import UNetGenerator, CycleGANGenerator, PatchGANDiscriminator
    
    try:
        job.status = 'training'
        
        # Create dataset and dataloader
        dataset = DWIPairedDataset(t1_volume, t2_volume, dwi_volumes, b_values)
        dataloader = DataLoader(dataset, batch_size=job.batch_size, shuffle=True, num_workers=0)
        
        # Initialize models based on model_id
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
        
        if job.model_id == 'cgan-v1':
            generator = UNetGenerator(n_channels=2, n_classes=1, bilinear=True)
        else:
            generator = CycleGANGenerator(input_channels=2, output_channels=1, n_residual_blocks=6)
        
        discriminator = PatchGANDiscriminator(input_channels=3)
        
        # Initialize trainer
        trainer = GANTrainer(generator, discriminator, device=device)
        
        # Training loop
        for epoch in range(job.epochs):
            job.current_epoch = epoch + 1
            
            def epoch_callback(e, batch, total, losses, prog):
                job.progress = ((epoch + prog / 100) / job.epochs) * 100
                job.losses = losses
                if progress_callback:
                    asyncio.create_task(progress_callback(job))
            
            epoch_losses = trainer.train_epoch(dataloader, epoch, epoch_callback)
            job.losses = epoch_losses
            
            # Save checkpoint every 10 epochs
            if (epoch + 1) % 10 == 0:
                checkpoint_path = weights_dir / f"{job.model_id}_epoch{epoch+1}.pth"
                trainer.save_checkpoint(checkpoint_path, epoch + 1)
            
            await asyncio.sleep(0.1)  # Allow other tasks to run
        
        # Save final weights
        final_weights_path = weights_dir / f"{job.model_id}_weights.pth"
        torch.save(generator.state_dict(), final_weights_path)
        
        job.status = 'completed'
        job.progress = 100.0
        logger.info(f"Training job {job.job_id} completed. Weights saved to {final_weights_path}")
        
    except Exception as e:
        job.status = 'failed'
        job.error_message = str(e)
        logger.error(f"Training job {job.job_id} failed: {e}")
        raise
