"""
ADC (Apparent Diffusion Coefficient) Map Calculation Module.

Calculates ADC maps from DWI images at multiple b-values using the
Stejskal-Tanner equation: S(b) = S(0) * exp(-b * ADC)

Rearranging: ADC = -ln(S(b)/S(0)) / b

For multiple b-values, uses linear regression on ln(S) vs b.
Uses numpy-only implementation for lightweight deployment.
"""

import numpy as np
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

# ADC ranges for clinical interpretation (in mm²/s × 10⁻³)
ADC_RANGES = {
    'restricted': (0.0, 0.8),      # Acute stroke, tumor (high cellularity)
    'normal_brain': (0.7, 1.1),   # Normal brain parenchyma
    'csf': (2.5, 4.0),            # Cerebrospinal fluid
    'edema': (1.0, 1.5),          # Vasogenic edema
}


def calculate_adc_two_point(
    s0: np.ndarray,
    sb: np.ndarray,
    b_value: int,
    min_signal: float = 1e-6
) -> np.ndarray:
    """
    Calculate ADC using two-point method (S0 and one b-value).
    
    ADC = -ln(Sb/S0) / b
    
    Args:
        s0: Signal at b=0 (baseline)
        sb: Signal at b=b_value
        b_value: The b-value in s/mm²
        min_signal: Minimum signal to avoid log(0)
    
    Returns:
        ADC map in mm²/s
    """
    # Avoid division by zero and log of zero
    s0_safe = np.maximum(s0.astype(np.float64), min_signal)
    sb_safe = np.maximum(sb.astype(np.float64), min_signal)
    
    # Calculate ratio
    ratio = sb_safe / s0_safe
    ratio = np.clip(ratio, min_signal, 1.0)  # Ratio should be <= 1
    
    # Calculate ADC
    b_sec_mm2 = b_value / 1000.0  # Convert to s/mm² if needed
    adc = -np.log(ratio) / b_value
    
    # Clip to reasonable physiological range (0 to 5 × 10⁻³ mm²/s)
    adc = np.clip(adc, 0, 0.005)
    
    return adc


def calculate_adc_multipoint(
    dwi_images: Dict[int, np.ndarray],
    b_values: Optional[List[int]] = None,
    min_signal: float = 1e-6
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Calculate ADC using linear regression on multiple b-values.
    
    Uses: ln(S) = ln(S0) - b * ADC
    
    Args:
        dwi_images: Dict mapping b-value -> image array
        b_values: List of b-values to use (defaults to all available)
        min_signal: Minimum signal threshold
    
    Returns:
        Tuple of (ADC map, statistics dict)
    """
    if b_values is None:
        b_values = sorted(dwi_images.keys())
    
    if len(b_values) < 2:
        raise ValueError("Need at least 2 b-values for ADC calculation")
    
    # Get image shape from first image
    shape = dwi_images[b_values[0]].shape
    
    # Prepare arrays for linear regression
    n_bvalues = len(b_values)
    b_array = np.array(b_values, dtype=np.float64)
    
    # Stack all images: (n_bvalues, H, W)
    signal_stack = np.stack([
        np.maximum(dwi_images[bv].astype(np.float64), min_signal)
        for bv in b_values
    ], axis=0)
    
    # Take natural log
    ln_signal = np.log(signal_stack)
    
    # Linear regression: ln(S) = a - b * ADC
    # Using least squares: ADC = -cov(b, ln(S)) / var(b)
    
    b_mean = b_array.mean()
    b_var = ((b_array - b_mean) ** 2).sum()
    
    # Broadcast b_values for computation
    b_centered = (b_array - b_mean).reshape(-1, 1, 1)
    ln_centered = ln_signal - ln_signal.mean(axis=0, keepdims=True)
    
    # Covariance
    cov = (b_centered * ln_centered).sum(axis=0)
    
    # ADC = -slope = -cov/var
    adc = -cov / b_var
    
    # Clip to physiological range
    adc = np.clip(adc, 0, 0.005)
    
    # Calculate statistics
    mask = adc > 0
    stats = {
        'mean': float(np.mean(adc[mask])) if mask.any() else 0,
        'std': float(np.std(adc[mask])) if mask.any() else 0,
        'min': float(np.min(adc[mask])) if mask.any() else 0,
        'max': float(np.max(adc[mask])) if mask.any() else 0,
        'median': float(np.median(adc[mask])) if mask.any() else 0,
    }
    
    return adc, stats


def adc_to_display(
    adc: np.ndarray,
    display_range: Tuple[float, float] = (0, 0.003),
    colormap: str = 'jet'
) -> np.ndarray:
    """
    Convert ADC map to displayable image.
    
    Args:
        adc: ADC map in mm²/s
        display_range: (min, max) ADC values for display
        colormap: Colormap name (not used in grayscale mode)
    
    Returns:
        8-bit grayscale or color image
    """
    # Normalize to display range
    adc_norm = (adc - display_range[0]) / (display_range[1] - display_range[0])
    adc_norm = np.clip(adc_norm, 0, 1)
    
    # Convert to 8-bit
    display = (adc_norm * 255).astype(np.uint8)
    
    return display


def calculate_adc_volume(
    dwi_volumes: Dict[int, np.ndarray],
    b_values: Optional[List[int]] = None
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """
    Calculate ADC for entire 3D volume, slice by slice.
    
    Args:
        dwi_volumes: Dict mapping b-value -> volume array (D, H, W)
        b_values: List of b-values to use
    
    Returns:
        Tuple of (ADC volume, list of per-slice statistics)
    """
    if b_values is None:
        b_values = sorted(dwi_volumes.keys())
    
    # Get volume shape
    n_slices = dwi_volumes[b_values[0]].shape[0]
    
    adc_slices = []
    stats_list = []
    
    for i in range(n_slices):
        # Extract slice for each b-value
        slice_images = {bv: dwi_volumes[bv][i] for bv in b_values}
        
        adc_slice, stats = calculate_adc_multipoint(slice_images, b_values)
        adc_slices.append(adc_slice)
        stats_list.append(stats)
    
    adc_volume = np.stack(adc_slices, axis=0)
    
    return adc_volume, stats_list


def interpret_adc(adc_value: float) -> str:
    """
    Provide clinical interpretation of ADC value.
    
    Args:
        adc_value: ADC in mm²/s
    
    Returns:
        Clinical interpretation string
    """
    adc_e3 = adc_value * 1000  # Convert to × 10⁻³ mm²/s
    
    if adc_e3 < ADC_RANGES['restricted'][1]:
        return "Difusão restrita - suspeita de AVC agudo ou alta celularidade tumoral"
    elif ADC_RANGES['normal_brain'][0] <= adc_e3 <= ADC_RANGES['normal_brain'][1]:
        return "Valores normais para parênquima cerebral"
    elif ADC_RANGES['edema'][0] <= adc_e3 <= ADC_RANGES['edema'][1]:
        return "Compatível com edema vasogênico"
    elif adc_e3 >= ADC_RANGES['csf'][0]:
        return "Valores elevados - compatível com líquor ou necrose"
    else:
        return "Valor intermediário - correlacionar clinicamente"


def create_adc_report(
    adc_volume: np.ndarray,
    stats_list: List[Dict[str, float]]
) -> Dict[str, any]:
    """
    Create comprehensive ADC analysis report.
    
    Args:
        adc_volume: 3D ADC volume
        stats_list: Per-slice statistics
    
    Returns:
        Report dictionary
    """
    # Global statistics
    all_values = adc_volume[adc_volume > 0]
    
    global_stats = {
        'mean': float(np.mean(all_values)),
        'std': float(np.std(all_values)),
        'min': float(np.min(all_values)),
        'max': float(np.max(all_values)),
        'median': float(np.median(all_values)),
        'percentile_5': float(np.percentile(all_values, 5)),
        'percentile_95': float(np.percentile(all_values, 95)),
    }
    
    # Tissue classification (rough estimation)
    restricted_percent = (all_values < 0.0008).sum() / len(all_values) * 100
    normal_percent = ((all_values >= 0.0007) & (all_values <= 0.0011)).sum() / len(all_values) * 100
    elevated_percent = (all_values > 0.0015).sum() / len(all_values) * 100
    
    report = {
        'global_stats': global_stats,
        'per_slice_stats': stats_list,
        'tissue_distribution': {
            'restricted_diffusion_percent': round(restricted_percent, 2),
            'normal_percent': round(normal_percent, 2),
            'elevated_percent': round(elevated_percent, 2),
        },
        'interpretation': interpret_adc(global_stats['mean']),
        'unit': 'mm²/s',
        'n_slices': len(stats_list),
    }
    
    return report
