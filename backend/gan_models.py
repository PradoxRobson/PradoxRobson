"""
GAN Models for DWI Synthesis from T1/T2 MRI images.

This module contains PyTorch implementations of various GAN architectures
for synthesizing Diffusion Weighted Images (DWI) from structural MRI (T1/T2).

Architectures:
- Conditional GAN (cGAN) with U-Net Generator
- CycleGAN with ResNet blocks
- SSIM-CycleGAN with structural similarity loss
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# ===================== U-NET COMPONENTS =====================

class DoubleConv(nn.Module):
    """Double convolution block for U-Net"""
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with maxpool then double conv"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling then double conv"""
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        # Handle size mismatch
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


# ===================== U-NET GENERATOR =====================

class UNetGenerator(nn.Module):
    """
    U-Net based generator for DWI synthesis.
    Takes T1 and T2 images as input (2 channels) and generates DWI at specified b-value.
    """
    def __init__(self, n_channels=2, n_classes=1, bilinear=False):
        super().__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        # B-value embedding
        self.b_value_embed = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 64)
        )

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1
        self.down4 = Down(512, 1024 // factor)
        
        # Bottleneck with b-value conditioning
        self.bottleneck = nn.Sequential(
            nn.Conv2d(1024 // factor + 64, 1024 // factor, kernel_size=1),
            nn.ReLU(inplace=True)
        )
        
        self.up1 = Up(1024, 512 // factor, bilinear)
        self.up2 = Up(512, 256 // factor, bilinear)
        self.up3 = Up(256, 128 // factor, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x, b_value):
        """
        Args:
            x: Input tensor (B, 2, H, W) - T1 and T2 stacked
            b_value: B-value tensor (B, 1)
        Returns:
            Synthesized DWI image (B, 1, H, W)
        """
        # Encode
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        
        # B-value conditioning at bottleneck
        b_embed = self.b_value_embed(b_value)  # (B, 64)
        b_embed = b_embed.view(b_embed.size(0), 64, 1, 1)
        b_embed = b_embed.expand(-1, -1, x5.size(2), x5.size(3))
        x5 = torch.cat([x5, b_embed], dim=1)
        x5 = self.bottleneck(x5)
        
        # Decode
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return torch.sigmoid(logits)


# ===================== RESNET BLOCKS FOR CYCLEGAN =====================

class ResNetBlock(nn.Module):
    """Residual block for CycleGAN generator"""
    def __init__(self, channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3),
            nn.InstanceNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(channels, channels, kernel_size=3),
            nn.InstanceNorm2d(channels)
        )

    def forward(self, x):
        return x + self.block(x)


class CycleGANGenerator(nn.Module):
    """
    CycleGAN generator with ResNet blocks.
    Suitable for unpaired image-to-image translation.
    """
    def __init__(self, input_channels=2, output_channels=1, n_residual_blocks=9):
        super().__init__()
        
        # Initial convolution
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, 64, kernel_size=7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        ]
        
        # Downsampling
        in_features = 64
        out_features = in_features * 2
        for _ in range(2):
            model += [
                nn.Conv2d(in_features, out_features, kernel_size=3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features * 2
        
        # Residual blocks
        for _ in range(n_residual_blocks):
            model += [ResNetBlock(in_features)]
        
        # Upsampling
        out_features = in_features // 2
        for _ in range(2):
            model += [
                nn.ConvTranspose2d(in_features, out_features, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
            out_features = in_features // 2
        
        # Output layer
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_channels, kernel_size=7),
            nn.Tanh()
        ]
        
        self.model = nn.Sequential(*model)
        
        # B-value conditioning (simple scaling approach)
        self.b_value_scale = nn.Sequential(
            nn.Linear(1, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, x, b_value):
        """
        Args:
            x: Input tensor (B, 2, H, W) - T1 and T2 stacked
            b_value: B-value tensor (B, 1)
        """
        base_output = self.model(x)
        
        # Apply b-value dependent scaling (simulating diffusion attenuation)
        scale = self.b_value_scale(b_value / 1400.0)  # Normalize b-value
        scale = scale.view(-1, 1, 1, 1)
        
        # Higher b-values = more attenuation
        output = base_output * (1 - 0.7 * (1 - scale))
        return (output + 1) / 2  # Convert from [-1, 1] to [0, 1]


# ===================== DISCRIMINATOR =====================

class PatchGANDiscriminator(nn.Module):
    """PatchGAN discriminator for conditional GAN"""
    def __init__(self, input_channels=3):  # T1 + T2 + DWI
        super().__init__()
        
        def discriminator_block(in_filters, out_filters, normalize=True):
            layers = [nn.Conv2d(in_filters, out_filters, kernel_size=4, stride=2, padding=1)]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers
        
        self.model = nn.Sequential(
            *discriminator_block(input_channels, 64, normalize=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(512, 1, kernel_size=4, padding=1)
        )

    def forward(self, img):
        return self.model(img)


# ===================== DWI SYNTHESIS MODEL WRAPPER =====================

class DWISynthesisModel:
    """
    High-level wrapper for DWI synthesis models.
    Handles model loading, inference, and preprocessing.
    """
    
    AVAILABLE_MODELS = {
        'cgan-v1': {
            'class': UNetGenerator,
            'params': {'n_channels': 2, 'n_classes': 1, 'bilinear': True},
            'name': 'Conditional GAN v1',
            'weights_file': 'cgan_v1_weights.pth'
        },
        'cyclegan-v2': {
            'class': CycleGANGenerator,
            'params': {'input_channels': 2, 'output_channels': 1, 'n_residual_blocks': 6},
            'name': 'CycleGAN v2',
            'weights_file': 'cyclegan_v2_weights.pth'
        },
        'ssim-cyclegan': {
            'class': CycleGANGenerator,
            'params': {'input_channels': 2, 'output_channels': 1, 'n_residual_blocks': 9},
            'name': 'SSIM-CycleGAN',
            'weights_file': 'ssim_cyclegan_weights.pth'
        }
    }
    
    def __init__(self, model_id: str = 'cgan-v1', weights_dir: Path = None, device: str = None):
        """
        Initialize the DWI synthesis model.
        
        Args:
            model_id: ID of the model to use
            weights_dir: Directory containing model weights
            device: Device to run inference on ('cpu' or 'cuda')
        """
        if model_id not in self.AVAILABLE_MODELS:
            raise ValueError(f"Unknown model: {model_id}")
        
        self.model_id = model_id
        self.model_config = self.AVAILABLE_MODELS[model_id]
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.weights_dir = weights_dir or Path(__file__).parent / 'weights'
        
        # Initialize model
        self.model = self.model_config['class'](**self.model_config['params'])
        self.model.to(self.device)
        self.model.eval()
        
        # Try to load weights
        self._load_weights()
    
    def _load_weights(self):
        """Load pre-trained weights if available"""
        weights_path = self.weights_dir / self.model_config['weights_file']
        if weights_path.exists():
            try:
                state_dict = torch.load(weights_path, map_location=self.device)
                self.model.load_state_dict(state_dict)
                logger.info(f"Loaded weights from {weights_path}")
                self.weights_loaded = True
            except Exception as e:
                logger.warning(f"Failed to load weights: {e}. Using random initialization.")
                self.weights_loaded = False
        else:
            logger.info(f"No weights found at {weights_path}. Using simulated synthesis.")
            self.weights_loaded = False
    
    def preprocess(self, t1_array: np.ndarray, t2_array: np.ndarray) -> torch.Tensor:
        """
        Preprocess T1 and T2 images for model input.
        
        Args:
            t1_array: T1 image as numpy array (H, W) or (H, W, 1)
            t2_array: T2 image as numpy array (H, W) or (H, W, 1)
        
        Returns:
            Preprocessed tensor (1, 2, H, W)
        """
        # Ensure 2D
        if t1_array.ndim == 3:
            t1_array = t1_array[:, :, 0]
        if t2_array.ndim == 3:
            t2_array = t2_array[:, :, 0]
        
        # Normalize to [0, 1]
        t1_norm = t1_array.astype(np.float32) / 255.0
        t2_norm = t2_array.astype(np.float32) / 255.0
        
        # Stack channels
        combined = np.stack([t1_norm, t2_norm], axis=0)
        
        # Convert to tensor
        tensor = torch.from_numpy(combined).unsqueeze(0)  # (1, 2, H, W)
        
        return tensor.to(self.device)
    
    def postprocess(self, output: torch.Tensor) -> np.ndarray:
        """
        Postprocess model output to numpy array.
        
        Args:
            output: Model output tensor (1, 1, H, W)
        
        Returns:
            DWI image as numpy array (H, W) in range [0, 255]
        """
        output = output.squeeze().cpu().detach().numpy()
        output = np.clip(output * 255, 0, 255).astype(np.uint8)
        return output
    
    def synthesize(self, t1_array: np.ndarray, t2_array: np.ndarray, b_value: int) -> np.ndarray:
        """
        Synthesize DWI image from T1/T2 inputs.
        
        Args:
            t1_array: T1 image (H, W)
            t2_array: T2 image (H, W)
            b_value: Target b-value (0, 400, 800, 1000, 1400)
        
        Returns:
            Synthesized DWI image (H, W)
        """
        if not self.weights_loaded:
            # Fall back to mathematical simulation if no weights
            return self._simulate_dwi(t1_array, t2_array, b_value)
        
        with torch.no_grad():
            # Preprocess
            input_tensor = self.preprocess(t1_array, t2_array)
            b_tensor = torch.tensor([[b_value]], dtype=torch.float32).to(self.device)
            
            # Inference
            output = self.model(input_tensor, b_tensor)
            
            # Postprocess
            dwi_array = self.postprocess(output)
        
        return dwi_array
    
    def _simulate_dwi(self, t1_array: np.ndarray, t2_array: np.ndarray, b_value: int) -> np.ndarray:
        """
        Mathematical simulation of DWI synthesis when no trained model is available.
        Uses the Stejskal-Tanner equation: S(b) = S(0) * exp(-b * ADC)
        """
        from PIL import Image
        
        # Ensure 2D arrays
        if t1_array.ndim == 3:
            t1_array = t1_array[:, :, 0]
        if t2_array.ndim == 3:
            t2_array = t2_array[:, :, 0]
        
        # Resize if dimensions don't match
        if t1_array.shape != t2_array.shape:
            target_h = max(t1_array.shape[0], t2_array.shape[0])
            target_w = max(t1_array.shape[1], t2_array.shape[1])
            
            if t1_array.shape != (target_h, target_w):
                t1_img = Image.fromarray(t1_array)
                t1_array = np.array(t1_img.resize((target_w, target_h), Image.Resampling.BILINEAR))
            
            if t2_array.shape != (target_h, target_w):
                t2_img = Image.fromarray(t2_array)
                t2_array = np.array(t2_img.resize((target_w, target_h), Image.Resampling.BILINEAR))
        
        # Normalize inputs
        t1_norm = t1_array.astype(np.float32) / 255.0
        t2_norm = t2_array.astype(np.float32) / 255.0
        t2_norm = t2_array.astype(np.float32) / 255.0
        
        # Simulate ADC map from T1/T2
        # Higher T2 signal correlates with higher diffusion
        adc_sim = (t2_norm * 0.6 + (1 - t1_norm) * 0.4) * 0.003
        
        # S(0) approximation from T2
        s0 = t2_norm * 0.8 + t1_norm * 0.2
        
        # Apply diffusion attenuation
        b_normalized = b_value / 1000.0
        dwi_signal = s0 * np.exp(-b_normalized * adc_sim * 1000)
        
        # Add realistic noise
        noise_factor = 0.02 * (b_value / 1400)
        noise = np.random.normal(0, noise_factor, dwi_signal.shape)
        dwi_signal = np.clip(dwi_signal + noise, 0, 1)
        
        # Contrast enhancement
        dwi_signal = np.power(dwi_signal, 0.8)
        
        return (dwi_signal * 255).astype(np.uint8)
    
    def synthesize_volume(self, t1_volume: np.ndarray, t2_volume: np.ndarray, b_value: int) -> np.ndarray:
        """
        Synthesize DWI for entire 3D volume slice by slice.
        
        Args:
            t1_volume: T1 volume (D, H, W) where D is number of slices
            t2_volume: T2 volume (D, H, W)
            b_value: Target b-value
        
        Returns:
            Synthesized DWI volume (D, H, W)
        """
        n_slices = t1_volume.shape[0]
        dwi_volume = np.zeros_like(t1_volume)
        
        for i in range(n_slices):
            dwi_volume[i] = self.synthesize(t1_volume[i], t2_volume[i], b_value)
        
        return dwi_volume


# ===================== MODEL FACTORY =====================

def get_model(model_id: str = 'cgan-v1', weights_dir: Path = None) -> DWISynthesisModel:
    """
    Factory function to get a DWI synthesis model.
    
    Args:
        model_id: ID of the model ('cgan-v1', 'cyclegan-v2', 'ssim-cyclegan')
        weights_dir: Optional path to weights directory
    
    Returns:
        Initialized DWISynthesisModel instance
    """
    return DWISynthesisModel(model_id=model_id, weights_dir=weights_dir)
