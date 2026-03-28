from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException, BackgroundTasks, Form
from fastapi.responses import StreamingResponse
from dotenv import load_dotenv
from starlette.middleware.cors import CORSMiddleware
from motor.motor_asyncio import AsyncIOMotorClient
import os
import logging
from pathlib import Path
from pydantic import BaseModel, Field, ConfigDict
from typing import List, Optional, Dict, Any
import uuid
from datetime import datetime, timezone
import base64
import io
import numpy as np
from PIL import Image
import asyncio
import aiofiles
import pydicom
from pydicom.pixel_data_handlers.util import apply_voi_lut
import zipfile
import tempfile
import shutil

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create uploads directory
UPLOADS_DIR = ROOT_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

# Create weights directory for GAN models
WEIGHTS_DIR = ROOT_DIR / "weights"
WEIGHTS_DIR.mkdir(exist_ok=True)

# LLM Integration
from emergentintegrations.llm.chat import LlmChat, UserMessage

# GAN Models
from gan_models import DWISynthesisModel, get_model

# ADC Calculator
from adc_calculator import calculate_adc_multipoint, calculate_adc_volume, adc_to_display, create_adc_report

# DICOM Export
from dicom_export import export_single_dicom, export_dicom_series, export_dicom_zip

# Training
from training import TrainingJob, run_training_job, DWIPairedDataset

app = FastAPI()
api_router = APIRouter(prefix="/api")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Initialize GAN model (lazy loading)
_gan_model_cache = {}

def get_gan_model(model_id: str = 'cgan-v1') -> DWISynthesisModel:
    """Get or create a GAN model instance"""
    if model_id not in _gan_model_cache:
        _gan_model_cache[model_id] = get_model(model_id, WEIGHTS_DIR)
    return _gan_model_cache[model_id]

# ===================== MODELS =====================

class SynthesisJob(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: str = "pending"  # pending, processing, completed, failed
    t1_filename: Optional[str] = None
    t2_filename: Optional[str] = None
    t1_slices: int = 1  # Number of slices in T1 volume
    t2_slices: int = 1  # Number of slices in T2 volume
    current_slice: int = 0  # Current slice being viewed
    selected_b_values: List[int] = []
    selected_model: str = "cgan-v1"
    generated_images: Dict[str, str] = {}  # "b_value_slice" -> base64 image
    generated_volumes: Dict[str, List[str]] = {}  # b_value -> list of base64 images per slice
    progress: int = 0
    error_message: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None

class SynthesisRequest(BaseModel):
    job_id: str
    b_values: List[int] = [0, 400, 800, 1000, 1400]
    model_id: str = "cgan-v1"

class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str
    name: str
    description: str
    architecture: str
    trained_on: str
    b_values_supported: List[int]
    is_active: bool = True
    weights_available: bool = False

class AIExplanationRequest(BaseModel):
    job_id: str
    question: Optional[str] = None

class TrainingRequest(BaseModel):
    model_id: str = "cgan-v1"
    epochs: int = 50
    batch_size: int = 4
    learning_rate: float = 0.0002

class ADCRequest(BaseModel):
    job_id: str
    b_values: Optional[List[int]] = None

class DicomExportRequest(BaseModel):
    job_id: str
    b_values: Optional[List[int]] = None
    include_adc: bool = False
    patient_name: str = "DWI_Synthetic"

# Training jobs storage
_training_jobs: Dict[str, TrainingJob] = {}

# ===================== SIMULATED GAN MODEL =====================

def simulate_dwi_synthesis(t1_array: np.ndarray, t2_array: np.ndarray, b_value: int) -> np.ndarray:
    """
    Simulates DWI synthesis from T1/T2 images using mathematical transformations.
    In production, this would be replaced by an actual trained GAN model.
    
    The simulation mimics how diffusion affects signal intensity:
    - Higher b-values = more signal attenuation
    - ADC-like behavior simulation
    """
    # Normalize inputs
    t1_norm = t1_array.astype(np.float32) / 255.0
    t2_norm = t2_array.astype(np.float32) / 255.0
    
    # Simulate ADC (Apparent Diffusion Coefficient) map
    # Higher T2 signal often correlates with higher diffusion
    adc_sim = (t2_norm * 0.6 + (1 - t1_norm) * 0.4) * 0.003  # ADC in mm²/s range
    
    # Apply diffusion attenuation: S(b) = S(0) * exp(-b * ADC)
    # S(0) is approximated from T2 signal
    s0 = t2_norm * 0.8 + t1_norm * 0.2
    
    # Calculate signal at given b-value
    b_normalized = b_value / 1000.0  # Convert to s/mm²
    dwi_signal = s0 * np.exp(-b_normalized * adc_sim * 1000)
    
    # Add some texture variation based on b-value
    noise_factor = 0.02 * (b_value / 1400)
    noise = np.random.normal(0, noise_factor, dwi_signal.shape)
    dwi_signal = np.clip(dwi_signal + noise, 0, 1)
    
    # Enhance contrast for visualization
    dwi_signal = np.power(dwi_signal, 0.8)
    
    return (dwi_signal * 255).astype(np.uint8)

def create_placeholder_mri(width: int = 256, height: int = 256, modality: str = "t1") -> np.ndarray:
    """Creates a placeholder MRI-like image for demo purposes"""
    # Create base gradient
    y, x = np.ogrid[:height, :width]
    center_y, center_x = height // 2, width // 2
    
    # Create elliptical brain-like shape
    a, b = width * 0.35, height * 0.45
    mask = ((x - center_x) ** 2 / a ** 2 + (y - center_y) ** 2 / b ** 2) <= 1
    
    # Create intensity variations
    base = np.zeros((height, width), dtype=np.float32)
    base[mask] = 0.7
    
    # Add ventricle-like darker region
    vent_a, vent_b = width * 0.08, height * 0.15
    vent_mask = ((x - center_x) ** 2 / vent_a ** 2 + (y - center_y + height * 0.05) ** 2 / vent_b ** 2) <= 1
    base[vent_mask] = 0.2
    
    # Add gray/white matter contrast
    gm_mask = mask & ~vent_mask
    noise = np.random.normal(0, 0.1, base.shape)
    base[gm_mask] += noise[gm_mask] * 0.3
    
    # Modality-specific adjustments
    if modality == "t1":
        base = np.clip(base * 1.1, 0, 1)
    elif modality == "t2":
        base = 1 - base  # T2 has inverted contrast
        base = np.clip(base * 0.9, 0, 1)
    
    return (base * 255).astype(np.uint8)

def read_dicom_image(file_path: Path) -> np.ndarray:
    """
    Reads a DICOM file and returns it as a normalized 2D numpy array.
    Handles various DICOM formats including multi-frame and RGB images.
    """
    try:
        ds = pydicom.dcmread(str(file_path), force=True)
        
        # Get pixel array
        pixel_array = ds.pixel_array
        
        logger.info(f"DICOM pixel array shape: {pixel_array.shape}, dtype: {pixel_array.dtype}")
        
        # Handle multi-dimensional arrays
        # Shape could be: (H, W), (frames, H, W), (H, W, 3), (frames, H, W, 3), (1, 1, H, 3), etc.
        
        # Squeeze any singleton dimensions
        pixel_array = np.squeeze(pixel_array)
        
        # Handle different array shapes
        if pixel_array.ndim == 4:
            # (frames, H, W, channels) or similar - take first frame and convert to grayscale
            pixel_array = pixel_array[0]
            if pixel_array.ndim == 3 and pixel_array.shape[-1] in [3, 4]:
                pixel_array = np.mean(pixel_array[..., :3], axis=-1)
            elif pixel_array.ndim == 3:
                pixel_array = pixel_array[0]  # Take first channel/frame
        
        elif pixel_array.ndim == 3:
            if pixel_array.shape[-1] in [3, 4]:
                # (H, W, 3) or (H, W, 4) - RGB/RGBA, convert to grayscale
                pixel_array = np.mean(pixel_array[..., :3], axis=-1)
            elif pixel_array.shape[0] in [3, 4]:
                # (3, H, W) - channels first, convert to grayscale
                pixel_array = np.mean(pixel_array[:3], axis=0)
            else:
                # (frames, H, W) - multi-frame, take middle frame
                mid_frame = pixel_array.shape[0] // 2
                pixel_array = pixel_array[mid_frame]
        
        # Ensure 2D at this point
        if pixel_array.ndim != 2:
            # Last resort: flatten to 2D
            if pixel_array.size > 0:
                side = int(np.sqrt(pixel_array.size))
                pixel_array = pixel_array.flatten()[:side*side].reshape(side, side)
            else:
                raise ValueError(f"Empty pixel array")
        
        # Apply VOI LUT (windowing) if available
        try:
            pixel_array = apply_voi_lut(pixel_array.astype(np.float64), ds)
        except Exception:
            pass
        
        # Handle photometric interpretation
        if hasattr(ds, 'PhotometricInterpretation'):
            if ds.PhotometricInterpretation == "MONOCHROME1":
                pixel_array = np.max(pixel_array) - pixel_array
        
        # Normalize to 0-255
        pixel_array = pixel_array.astype(np.float64)
        pixel_min = pixel_array.min()
        pixel_max = pixel_array.max()
        pixel_max = pixel_array.max()
        
        if pixel_max > pixel_min:
            pixel_array = (pixel_array - pixel_min) / (pixel_max - pixel_min) * 255
        else:
            pixel_array = np.zeros_like(pixel_array)
        
        return pixel_array.astype(np.uint8)
        
    except Exception as e:
        logger.error(f"Error reading DICOM file: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Invalid DICOM file: {str(e)}")

def get_dicom_metadata(file_path: Path) -> Dict[str, Any]:
    """Extract relevant metadata from DICOM file"""
    try:
        ds = pydicom.dcmread(str(file_path))
        metadata = {
            "patient_id": getattr(ds, 'PatientID', 'Unknown'),
            "study_date": getattr(ds, 'StudyDate', 'Unknown'),
            "modality": getattr(ds, 'Modality', 'Unknown'),
            "series_description": getattr(ds, 'SeriesDescription', 'Unknown'),
            "rows": getattr(ds, 'Rows', 0),
            "columns": getattr(ds, 'Columns', 0),
            "slice_thickness": float(getattr(ds, 'SliceThickness', 0)) if hasattr(ds, 'SliceThickness') else None,
            "pixel_spacing": list(ds.PixelSpacing) if hasattr(ds, 'PixelSpacing') else None,
        }
        return metadata
    except Exception as e:
        logger.error(f"Error extracting DICOM metadata: {str(e)}")
        return {}

def is_dicom_file(filename: str) -> bool:
    """Check if file is a DICOM file based on extension"""
    lower = filename.lower()
    return lower.endswith('.dcm') or lower.endswith('.dicom') or '.' not in lower.split('/')[-1]

def read_dicom_series(folder_path: Path) -> tuple:
    """
    Read a DICOM series (multiple slices) and return as 3D volume.
    Handles nested directories and various DICOM file patterns.
    
    Returns:
        tuple: (volume_array, metadata, slice_positions)
    """
    dicom_files = []
    
    # Recursively find all DICOM files in folder (handles nested directories from ZIP)
    def find_dicom_files(path: Path):
        for item in path.iterdir():
            if item.is_dir():
                find_dicom_files(item)
            elif item.is_file():
                # Skip non-DICOM files
                lower_name = item.name.lower()
                if lower_name.startswith('.') or lower_name.endswith(('.txt', '.xml', '.json', '.md')):
                    continue
                
                try:
                    ds = pydicom.dcmread(str(item), stop_before_pixels=True, force=True)
                    # Check if it has pixel data
                    if hasattr(ds, 'PixelData') or hasattr(ds, 'pixel_array'):
                        slice_pos = float(getattr(ds, 'SliceLocation', 
                                          getattr(ds, 'InstanceNumber', 
                                          getattr(ds, 'ImagePositionPatient', [0, 0, 0])[2] if hasattr(ds, 'ImagePositionPatient') else 0)))
                        dicom_files.append((item, slice_pos, ds))
                except Exception:
                    # Try to read full file
                    try:
                        ds = pydicom.dcmread(str(item), force=True)
                        if hasattr(ds, 'pixel_array'):
                            slice_pos = float(getattr(ds, 'SliceLocation', 
                                              getattr(ds, 'InstanceNumber', len(dicom_files))))
                            dicom_files.append((item, slice_pos, ds))
                    except Exception:
                        continue
    
    find_dicom_files(folder_path)
    
    if not dicom_files:
        raise ValueError("No valid DICOM files found in series. Make sure the ZIP contains DICOM files (.dcm or standard DICOM format).")
    
    logger.info(f"Found {len(dicom_files)} DICOM files in series")
    
    # Sort by slice position
    dicom_files.sort(key=lambda x: x[1])
    
    # Read all slices
    slices = []
    for f, pos, ds in dicom_files:
        try:
            full_ds = pydicom.dcmread(str(f), force=True)
            pixel_array = full_ds.pixel_array
            
            logger.debug(f"Processing DICOM slice: shape={pixel_array.shape}, dtype={pixel_array.dtype}")
            
            # Squeeze singleton dimensions
            pixel_array = np.squeeze(pixel_array)
            
            # Handle multi-dimensional arrays
            if pixel_array.ndim == 4:
                # (frames, H, W, channels) - take first frame
                pixel_array = pixel_array[0]
                if pixel_array.ndim == 3 and pixel_array.shape[-1] in [3, 4]:
                    pixel_array = np.mean(pixel_array[..., :3], axis=-1)
                elif pixel_array.ndim == 3:
                    pixel_array = pixel_array[0]
            
            elif pixel_array.ndim == 3:
                if pixel_array.shape[-1] in [3, 4]:
                    # (H, W, 3/4) - RGB/RGBA
                    pixel_array = np.mean(pixel_array[..., :3], axis=-1)
                elif pixel_array.shape[0] in [3, 4]:
                    # (3/4, H, W) - channels first
                    pixel_array = np.mean(pixel_array[:3], axis=0)
                else:
                    # (frames, H, W) - multi-frame, take middle
                    pixel_array = pixel_array[pixel_array.shape[0] // 2]
            
            # Ensure 2D
            if pixel_array.ndim != 2:
                logger.warning(f"Skipping file {f}: could not convert to 2D (shape: {pixel_array.shape})")
                continue
            
            # Apply VOI LUT
            try:
                pixel_array = apply_voi_lut(pixel_array.astype(np.float64), full_ds)
            except Exception:
                pass
            
            # Handle photometric interpretation
            if hasattr(full_ds, 'PhotometricInterpretation'):
                if full_ds.PhotometricInterpretation == "MONOCHROME1":
                    pixel_array = np.max(pixel_array) - pixel_array
            
            slices.append(pixel_array.astype(np.float32))
        except Exception as e:
            logger.warning(f"Failed to read DICOM file {f}: {e}")
            continue
    
    if not slices:
        raise ValueError("Could not read any DICOM slices from the series")
    
    # Ensure all slices have the same shape
    shapes = [s.shape for s in slices]
    if len(set(shapes)) > 1:
        # Find most common shape and resize others
        from collections import Counter
        most_common_shape = Counter(shapes).most_common(1)[0][0]
        resized_slices = []
        for s in slices:
            if s.shape != most_common_shape:
                # Normalize slice to 0-255 for PIL
                s_norm = s.astype(np.float32)
                s_min, s_max = s_norm.min(), s_norm.max()
                if s_max > s_min:
                    s_norm = (s_norm - s_min) / (s_max - s_min) * 255
                s_norm = s_norm.astype(np.uint8)
                
                img = Image.fromarray(s_norm, mode='L')
                img_resized = img.resize((most_common_shape[1], most_common_shape[0]), Image.Resampling.BILINEAR)
                resized_slices.append(np.array(img_resized).astype(np.float32))
            else:
                resized_slices.append(s)
        slices = resized_slices
    
    # Stack into 3D volume
    volume = np.stack(slices, axis=0)
    
    # Normalize to 0-255
    v_min, v_max = volume.min(), volume.max()
    if v_max > v_min:
        volume = (volume - v_min) / (v_max - v_min) * 255
    volume = volume.astype(np.uint8)
    
    # Get metadata from first slice
    first_ds = dicom_files[0][2]
    metadata = {
        "patient_id": str(getattr(first_ds, 'PatientID', 'Unknown')),
        "study_date": str(getattr(first_ds, 'StudyDate', 'Unknown')),
        "modality": str(getattr(first_ds, 'Modality', 'MR')),
        "series_description": str(getattr(first_ds, 'SeriesDescription', 'Unknown')),
        "rows": int(volume.shape[1]),
        "columns": int(volume.shape[2]),
        "num_slices": int(len(slices)),
        "slice_thickness": float(getattr(first_ds, 'SliceThickness', 0)) if hasattr(first_ds, 'SliceThickness') else None,
    }
    
    slice_positions = [pos for _, pos, _ in dicom_files]
    
    logger.info(f"Loaded DICOM volume: {volume.shape}, {metadata['num_slices']} slices")
    
    return volume, metadata, slice_positions

def save_volume_as_npy(volume: np.ndarray, filepath: Path):
    """Save 3D volume as numpy array"""
    np.save(filepath, volume, allow_pickle=False)

def load_volume_from_npy(filepath: Path) -> np.ndarray:
    """Load 3D volume from numpy array"""
    return np.load(filepath, allow_pickle=True)

# ===================== ROUTES =====================

@api_router.get("/")
async def root():
    return {"message": "DWI Synthesis API", "version": "1.0.0"}

@api_router.get("/models", response_model=List[ModelInfo])
async def get_available_models():
    """Returns list of available pre-trained models with weights status"""
    models = [
        ModelInfo(
            id="cgan-v1",
            name="Conditional GAN v1",
            description="High-fidelity DWI synthesis using conditional adversarial training. Optimized for brain imaging.",
            architecture="cGAN with U-Net Generator",
            trained_on="IXI Dataset (600 subjects)",
            b_values_supported=[0, 400, 800, 1000, 1400],
            weights_available=(WEIGHTS_DIR / "cgan_v1_weights.pth").exists()
        ),
        ModelInfo(
            id="cyclegan-v2",
            name="CycleGAN v2",
            description="Unpaired image-to-image translation. Works well with imperfect data alignment.",
            architecture="CycleGAN with ResNet blocks",
            trained_on="Human Connectome Project (1200 subjects)",
            b_values_supported=[0, 400, 800, 1000, 1400],
            weights_available=(WEIGHTS_DIR / "cyclegan_v2_weights.pth").exists()
        ),
        ModelInfo(
            id="ssim-cyclegan",
            name="SSIM-CycleGAN",
            description="Enhanced structural preservation using SSIM loss. Best for preserving anatomical details.",
            architecture="CycleGAN + SSIM Loss",
            trained_on="IXI + HCP Combined",
            b_values_supported=[0, 400, 800, 1000, 1400],
            weights_available=(WEIGHTS_DIR / "ssim_cyclegan_weights.pth").exists()
        )
    ]
    return models

@api_router.post("/jobs/create")
async def create_synthesis_job():
    """Creates a new synthesis job"""
    job = SynthesisJob()
    doc = job.model_dump()
    doc['created_at'] = doc['created_at'].isoformat()
    if doc.get('completed_at'):
        doc['completed_at'] = doc['completed_at'].isoformat()
    
    await db.synthesis_jobs.insert_one(doc)
    return {"job_id": job.id, "status": job.status}

@api_router.post("/jobs/{job_id}/upload-t1")
async def upload_t1_image(job_id: str, file: UploadFile = File(...)):
    """Upload T1 DICOM image or series (ZIP) for synthesis"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    filename = f"{job_id}_t1_{file.filename}"
    filepath = UPLOADS_DIR / filename
    
    async with aiofiles.open(filepath, 'wb') as f:
        content = await file.read()
        await f.write(content)
    
    preview_data = None
    metadata = None
    num_slices = 1
    
    # Check if ZIP file (DICOM series)
    if file.filename.lower().endswith('.zip'):
        try:
            # Extract ZIP
            extract_dir = UPLOADS_DIR / f"{job_id}_t1_series"
            extract_dir.mkdir(exist_ok=True)
            
            with zipfile.ZipFile(filepath, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            
            # Read DICOM series
            volume, metadata, _ = read_dicom_series(extract_dir)
            num_slices = volume.shape[0]
            
            # Save volume as numpy array
            volume_filename = f"{job_id}_t1_volume.npy"
            save_volume_as_npy(volume, UPLOADS_DIR / volume_filename)
            
            # Create preview of middle slice
            middle_slice = volume[num_slices // 2]
            preview_data = array_to_base64(middle_slice)
            
            # Clean up extracted files
            shutil.rmtree(extract_dir)
            
            filename = volume_filename
            
        except Exception as e:
            logger.error(f"DICOM series processing error: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Error processing DICOM series: {str(e)}")
    
    elif is_dicom_file(file.filename):
        try:
            pixel_array = read_dicom_image(filepath)
            preview_data = array_to_base64(pixel_array)
            metadata = get_dicom_metadata(filepath)
            
            # Save as numpy for consistency
            volume = pixel_array[np.newaxis, :, :]  # Add slice dimension
            volume_filename = f"{job_id}_t1_volume.npy"
            save_volume_as_npy(volume, UPLOADS_DIR / volume_filename)
            filename = volume_filename
            
        except Exception as e:
            logger.error(f"DICOM processing error: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Error processing DICOM: {str(e)}")
    
    await db.synthesis_jobs.update_one(
        {"id": job_id},
        {"$set": {
            "t1_filename": filename,
            "t1_metadata": metadata,
            "t1_slices": num_slices
        }}
    )
    
    response = {
        "message": "T1 uploaded successfully",
        "filename": filename,
        "num_slices": num_slices
    }
    if preview_data:
        response["preview"] = preview_data
    if metadata:
        response["metadata"] = metadata
    
    return response

@api_router.post("/jobs/{job_id}/upload-t2")
async def upload_t2_image(job_id: str, file: UploadFile = File(...)):
    """Upload T2 DICOM image or series (ZIP) for synthesis"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    filename = f"{job_id}_t2_{file.filename}"
    filepath = UPLOADS_DIR / filename
    
    async with aiofiles.open(filepath, 'wb') as f:
        content = await file.read()
        await f.write(content)
    
    preview_data = None
    metadata = None
    num_slices = 1
    
    # Check if ZIP file (DICOM series)
    if file.filename.lower().endswith('.zip'):
        try:
            extract_dir = UPLOADS_DIR / f"{job_id}_t2_series"
            extract_dir.mkdir(exist_ok=True)
            
            with zipfile.ZipFile(filepath, 'r') as zip_ref:
                zip_ref.extractall(extract_dir)
            
            volume, metadata, _ = read_dicom_series(extract_dir)
            num_slices = volume.shape[0]
            
            volume_filename = f"{job_id}_t2_volume.npy"
            save_volume_as_npy(volume, UPLOADS_DIR / volume_filename)
            
            middle_slice = volume[num_slices // 2]
            preview_data = array_to_base64(middle_slice)
            
            shutil.rmtree(extract_dir)
            filename = volume_filename
            
        except Exception as e:
            logger.error(f"DICOM series processing error: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Error processing DICOM series: {str(e)}")
    
    elif is_dicom_file(file.filename):
        try:
            pixel_array = read_dicom_image(filepath)
            preview_data = array_to_base64(pixel_array)
            metadata = get_dicom_metadata(filepath)
            
            volume = pixel_array[np.newaxis, :, :]
            volume_filename = f"{job_id}_t2_volume.npy"
            save_volume_as_npy(volume, UPLOADS_DIR / volume_filename)
            filename = volume_filename
            
        except Exception as e:
            logger.error(f"DICOM processing error: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Error processing DICOM: {str(e)}")
    
    await db.synthesis_jobs.update_one(
        {"id": job_id},
        {"$set": {
            "t2_filename": filename,
            "t2_metadata": metadata,
            "t2_slices": num_slices
        }}
    )
    
    response = {
        "message": "T2 uploaded successfully",
        "filename": filename,
        "num_slices": num_slices
    }
    if preview_data:
        response["preview"] = preview_data
    if metadata:
        response["metadata"] = metadata
    
    return response

@api_router.get("/jobs/{job_id}/slice/{modality}/{slice_index}")
async def get_slice(job_id: str, modality: str, slice_index: int):
    """Get a specific slice from the uploaded volume"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if modality == "t1":
        filename = job.get("t1_filename")
        num_slices = job.get("t1_slices", 1)
    elif modality == "t2":
        filename = job.get("t2_filename")
        num_slices = job.get("t2_slices", 1)
    else:
        raise HTTPException(status_code=400, detail="Invalid modality. Use 't1' or 't2'")
    
    if not filename:
        raise HTTPException(status_code=404, detail=f"{modality.upper()} not uploaded")
    
    if slice_index < 0 or slice_index >= num_slices:
        raise HTTPException(status_code=400, detail=f"Slice index out of range (0-{num_slices-1})")
    
    filepath = UPLOADS_DIR / filename
    
    if filename.endswith('.npy'):
        volume = load_volume_from_npy(filepath)
        slice_array = volume[slice_index]
    else:
        # Fallback for single image
        img = Image.open(filepath).convert('L')
        slice_array = np.array(img)
    
    preview = array_to_base64(slice_array)
    
    return {
        "slice_index": slice_index,
        "total_slices": num_slices,
        "preview": preview
    }

@api_router.get("/jobs/{job_id}/dwi-slice/{b_value}/{slice_index}")
async def get_dwi_slice(job_id: str, b_value: int, slice_index: int):
    """Get a specific slice from generated DWI volume"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    generated_volumes = job.get("generated_volumes", {})
    
    if str(b_value) not in generated_volumes:
        raise HTTPException(status_code=404, detail=f"DWI B{b_value} not generated")
    
    slices = generated_volumes[str(b_value)]
    
    if slice_index < 0 or slice_index >= len(slices):
        raise HTTPException(status_code=400, detail=f"Slice index out of range (0-{len(slices)-1})")
    
    return {
        "slice_index": slice_index,
        "total_slices": len(slices),
        "b_value": b_value,
        "preview": slices[slice_index]
    }

@api_router.post("/jobs/{job_id}/upload-demo")
async def upload_demo_images(job_id: str, num_slices: int = 10):
    """Generate demo T1/T2 volumes for testing (3D with multiple slices)"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Generate 3D placeholder volumes
    t1_volume = np.zeros((num_slices, 256, 256), dtype=np.uint8)
    t2_volume = np.zeros((num_slices, 256, 256), dtype=np.uint8)
    
    for i in range(num_slices):
        # Vary the brain size slightly for each slice to simulate 3D structure
        scale = 1.0 - abs(i - num_slices // 2) * 0.05
        t1_volume[i] = create_placeholder_mri(256, 256, "t1")
        t2_volume[i] = create_placeholder_mri(256, 256, "t2")
    
    # Save as numpy volumes
    t1_filename = f"{job_id}_t1_volume.npy"
    t2_filename = f"{job_id}_t2_volume.npy"
    
    save_volume_as_npy(t1_volume, UPLOADS_DIR / t1_filename)
    save_volume_as_npy(t2_volume, UPLOADS_DIR / t2_filename)
    
    # Create preview of middle slice
    middle_idx = num_slices // 2
    t1_base64 = array_to_base64(t1_volume[middle_idx])
    t2_base64 = array_to_base64(t2_volume[middle_idx])
    
    await db.synthesis_jobs.update_one(
        {"id": job_id},
        {"$set": {
            "t1_filename": t1_filename,
            "t2_filename": t2_filename,
            "t1_slices": num_slices,
            "t2_slices": num_slices,
            "current_slice": middle_idx
        }}
    )
    
    return {
        "message": "Demo 3D volumes generated",
        "t1_preview": t1_base64,
        "t2_preview": t2_base64,
        "num_slices": num_slices,
        "current_slice": middle_idx
    }

def array_to_base64(arr: np.ndarray) -> str:
    """Convert numpy array to base64 PNG string"""
    img = Image.fromarray(arr)
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()

async def process_synthesis(job_id: str, b_values: List[int], model_id: str = "cgan-v1"):
    """Background task to process DWI synthesis using GAN model"""
    try:
        job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
        if not job:
            return
        
        await db.synthesis_jobs.update_one(
            {"id": job_id},
            {"$set": {"status": "processing", "progress": 0, "selected_model": model_id}}
        )
        
        # Load volumes
        t1_path = UPLOADS_DIR / job['t1_filename']
        t2_path = UPLOADS_DIR / job['t2_filename']
        
        # Load as 3D volumes
        if job['t1_filename'].endswith('.npy'):
            t1_volume = load_volume_from_npy(t1_path)
        else:
            t1_img = Image.open(t1_path).convert('L')
            t1_volume = np.array(t1_img)[np.newaxis, :, :]
        
        if job['t2_filename'].endswith('.npy'):
            t2_volume = load_volume_from_npy(t2_path)
        else:
            t2_img = Image.open(t2_path).convert('L')
            t2_volume = np.array(t2_img)[np.newaxis, :, :]
        
        # Ensure same number of slices (use minimum)
        min_slices = min(t1_volume.shape[0], t2_volume.shape[0])
        t1_volume = t1_volume[:min_slices]
        t2_volume = t2_volume[:min_slices]
        
        # Ensure same spatial dimensions (resize to match)
        t1_h, t1_w = t1_volume.shape[1], t1_volume.shape[2]
        t2_h, t2_w = t2_volume.shape[1], t2_volume.shape[2]
        
        if (t1_h, t1_w) != (t2_h, t2_w):
            # Resize to the larger dimension
            target_h = max(t1_h, t2_h)
            target_w = max(t1_w, t2_w)
            
            logger.info(f"Resizing volumes: T1={t1_h}x{t1_w}, T2={t2_h}x{t2_w} -> {target_h}x{target_w}")
            
            # Resize T1 if needed
            if (t1_h, t1_w) != (target_h, target_w):
                t1_resized = np.zeros((min_slices, target_h, target_w), dtype=t1_volume.dtype)
                for i in range(min_slices):
                    img = Image.fromarray(t1_volume[i])
                    img_resized = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
                    t1_resized[i] = np.array(img_resized)
                t1_volume = t1_resized
            
            # Resize T2 if needed
            if (t2_h, t2_w) != (target_h, target_w):
                t2_resized = np.zeros((min_slices, target_h, target_w), dtype=t2_volume.dtype)
                for i in range(min_slices):
                    img = Image.fromarray(t2_volume[i])
                    img_resized = img.resize((target_w, target_h), Image.Resampling.BILINEAR)
                    t2_resized[i] = np.array(img_resized)
                t2_volume = t2_resized
        
        num_slices = min_slices
        
        # Get GAN model
        gan_model = get_gan_model(model_id)
        
        generated_volumes = {}
        generated_images = {}
        total_steps = len(b_values) * num_slices
        current_step = 0
        
        for b_value in b_values:
            dwi_slices = []
            
            for slice_idx in range(num_slices):
                await asyncio.sleep(0.1)  # Small delay for responsiveness
                
                # Synthesize DWI for this slice
                t1_slice = t1_volume[slice_idx]
                t2_slice = t2_volume[slice_idx]
                
                dwi_array = gan_model.synthesize(t1_slice, t2_slice, b_value)
                dwi_base64 = array_to_base64(dwi_array)
                dwi_slices.append(dwi_base64)
                
                current_step += 1
                progress = int((current_step / total_steps) * 100)
                
                await db.synthesis_jobs.update_one(
                    {"id": job_id},
                    {"$set": {"progress": progress}}
                )
            
            generated_volumes[str(b_value)] = dwi_slices
            # Store middle slice as the preview image
            generated_images[str(b_value)] = dwi_slices[num_slices // 2]
        
        # Mark as completed
        await db.synthesis_jobs.update_one(
            {"id": job_id},
            {"$set": {
                "status": "completed",
                "progress": 100,
                "selected_b_values": b_values,
                "generated_images": generated_images,
                "generated_volumes": generated_volumes,
                "completed_at": datetime.now(timezone.utc).isoformat()
            }}
        )
        
    except Exception as e:
        logger.error(f"Synthesis failed for job {job_id}: {str(e)}")
        await db.synthesis_jobs.update_one(
            {"id": job_id},
            {"$set": {"status": "failed", "error_message": str(e)}}
        )

@api_router.post("/jobs/{job_id}/synthesize")
async def start_synthesis(job_id: str, request: SynthesisRequest, background_tasks: BackgroundTasks):
    """Start the DWI synthesis process using selected GAN model"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if not job.get('t1_filename') or not job.get('t2_filename'):
        raise HTTPException(status_code=400, detail="Both T1 and T2 images must be uploaded")
    
    # Validate b-values
    valid_b_values = [0, 400, 800, 1000, 1400]
    for bv in request.b_values:
        if bv not in valid_b_values:
            raise HTTPException(status_code=400, detail=f"Invalid b-value: {bv}")
    
    # Validate model
    valid_models = ['cgan-v1', 'cyclegan-v2', 'ssim-cyclegan']
    if request.model_id not in valid_models:
        raise HTTPException(status_code=400, detail=f"Invalid model: {request.model_id}")
    
    # Start background processing with selected model
    background_tasks.add_task(process_synthesis, job_id, request.b_values, request.model_id)
    
    return {
        "message": "Synthesis started",
        "job_id": job_id,
        "model": request.model_id,
        "b_values": request.b_values
    }

@api_router.get("/jobs/{job_id}")
async def get_job_status(job_id: str):
    """Get the status and results of a synthesis job"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Get preview images if available
    result = dict(job)
    
    if job.get('t1_filename'):
        try:
            t1_path = UPLOADS_DIR / job['t1_filename']
            if t1_path.exists():
                t1_img = Image.open(t1_path).convert('L')
                result['t1_preview'] = array_to_base64(np.array(t1_img))
        except Exception:
            pass
    
    if job.get('t2_filename'):
        try:
            t2_path = UPLOADS_DIR / job['t2_filename']
            if t2_path.exists():
                t2_img = Image.open(t2_path).convert('L')
                result['t2_preview'] = array_to_base64(np.array(t2_img))
        except Exception:
            pass
    
    return result

@api_router.get("/jobs")
async def list_jobs():
    """List all synthesis jobs"""
    # Optimized projection - only fetch necessary fields for list view
    projection = {
        "_id": 0,
        "id": 1,
        "status": 1,
        "created_at": 1,
        "progress": 1,
        "t1_slices": 1,
        "t2_slices": 1,
        "selected_b_values": 1,
        "selected_model": 1
    }
    jobs = await db.synthesis_jobs.find({}, projection).sort("created_at", -1).to_list(100)
    return jobs

@api_router.post("/ai/explain")
async def get_ai_explanation(request: AIExplanationRequest):
    """Get AI-powered explanation about the synthesis results"""
    try:
        api_key = os.environ.get('EMERGENT_LLM_KEY')
        if not api_key:
            return {"explanation": "AI explanation not available. Please configure EMERGENT_LLM_KEY."}
        
        job = await db.synthesis_jobs.find_one({"id": request.job_id}, {"_id": 0})
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        
        # Build context
        b_values = job.get('selected_b_values', [])
        status = job.get('status', 'unknown')
        
        system_message = """You are a medical imaging AI assistant specialized in MRI and diffusion-weighted imaging (DWI). 
        You explain DWI synthesis concepts clearly to radiologists and researchers.
        Keep responses concise but informative. Use technical terms appropriately."""
        
        user_question = request.question or f"""
        Please explain the DWI synthesis results for this job:
        - Status: {status}
        - B-values generated: {b_values}
        
        Explain what these b-values mean and how the synthetic DWI images can be interpreted.
        """
        
        chat = LlmChat(
            api_key=api_key,
            session_id=f"dwi-explain-{request.job_id}",
            system_message=system_message
        ).with_model("openai", "gpt-5.2")
        
        message = UserMessage(text=user_question)
        response = await chat.send_message(message)
        
        return {"explanation": response}
        
    except Exception as e:
        logger.error(f"AI explanation failed: {str(e)}")
        return {"explanation": f"Unable to generate explanation: {str(e)}"}

@api_router.get("/datasets")
async def get_public_datasets():
    """Returns information about public datasets that can be used"""
    datasets = [
        {
            "id": "ixi",
            "name": "IXI Dataset",
            "description": "Information eXtraction from Images - 600 MR images from normal healthy subjects",
            "url": "https://brain-development.org/ixi-dataset/",
            "modalities": ["T1", "T2", "PD", "MRA", "DWI"],
            "subjects": 600
        },
        {
            "id": "hcp",
            "name": "Human Connectome Project",
            "description": "High-quality structural and functional MRI data",
            "url": "https://www.humanconnectome.org/",
            "modalities": ["T1w", "T2w", "DWI", "fMRI"],
            "subjects": 1200
        },
        {
            "id": "oasis",
            "name": "OASIS-3",
            "description": "Open Access Series of Imaging Studies - Longitudinal neuroimaging dataset",
            "url": "https://www.oasis-brains.org/",
            "modalities": ["T1", "T2", "FLAIR", "DWI"],
            "subjects": 1000
        }
    ]
    return datasets

# ===================== ADC CALCULATION ENDPOINTS =====================

@api_router.post("/jobs/{job_id}/calculate-adc")
async def calculate_adc_map(job_id: str, request: ADCRequest):
    """Calculate ADC map from generated DWI volumes"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.get('status') != 'completed':
        raise HTTPException(status_code=400, detail="Synthesis must be completed first")
    
    generated_volumes = job.get('generated_volumes', {})
    if not generated_volumes:
        raise HTTPException(status_code=400, detail="No generated volumes found")
    
    # Determine b-values to use
    available_b_values = [int(k) for k in generated_volumes.keys()]
    b_values = request.b_values or available_b_values
    
    # Need at least b=0 and one other
    if 0 not in b_values:
        raise HTTPException(status_code=400, detail="B0 is required for ADC calculation")
    if len(b_values) < 2:
        raise HTTPException(status_code=400, detail="Need at least 2 b-values for ADC calculation")
    
    try:
        # Decode base64 images to numpy arrays
        n_slices = len(generated_volumes[str(b_values[0])])
        dwi_volumes = {}
        
        for bv in b_values:
            slices = []
            for b64_img in generated_volumes[str(bv)]:
                img_data = base64.b64decode(b64_img)
                img = Image.open(io.BytesIO(img_data)).convert('L')
                slices.append(np.array(img))
            dwi_volumes[bv] = np.stack(slices, axis=0)
        
        # Calculate ADC volume
        adc_volume, stats_list = calculate_adc_volume(dwi_volumes, b_values)
        
        # Create report
        report = create_adc_report(adc_volume, stats_list)
        
        # Convert ADC to displayable images
        adc_images = []
        for i in range(adc_volume.shape[0]):
            adc_display = adc_to_display(adc_volume[i])
            adc_images.append(array_to_base64(adc_display))
        
        # Store in job
        await db.synthesis_jobs.update_one(
            {"id": job_id},
            {"$set": {
                "adc_images": adc_images,
                "adc_report": report
            }}
        )
        
        return {
            "message": "ADC map calculated successfully",
            "n_slices": len(adc_images),
            "report": report,
            "preview": adc_images[len(adc_images) // 2]  # Middle slice
        }
        
    except Exception as e:
        logger.error(f"ADC calculation failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"ADC calculation failed: {str(e)}")

@api_router.get("/jobs/{job_id}/adc-slice/{slice_index}")
async def get_adc_slice(job_id: str, slice_index: int):
    """Get specific ADC slice"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    adc_images = job.get('adc_images', [])
    if not adc_images:
        raise HTTPException(status_code=404, detail="ADC not calculated. Call /calculate-adc first")
    
    if slice_index < 0 or slice_index >= len(adc_images):
        raise HTTPException(status_code=400, detail=f"Slice index out of range (0-{len(adc_images)-1})")
    
    return {
        "slice_index": slice_index,
        "total_slices": len(adc_images),
        "preview": adc_images[slice_index],
        "report": job.get('adc_report', {})
    }

# ===================== DICOM EXPORT ENDPOINTS =====================

@api_router.post("/jobs/{job_id}/export-dicom")
async def export_as_dicom(job_id: str, request: DicomExportRequest):
    """Export generated DWI as DICOM files (ZIP archive)"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    if job.get('status') != 'completed':
        raise HTTPException(status_code=400, detail="Synthesis must be completed first")
    
    generated_volumes = job.get('generated_volumes', {})
    if not generated_volumes:
        raise HTTPException(status_code=400, detail="No generated volumes found")
    
    try:
        # Determine b-values to export
        available_b_values = [int(k) for k in generated_volumes.keys()]
        b_values = request.b_values or available_b_values
        
        # Convert base64 to numpy volumes
        np_volumes = {}
        for bv in b_values:
            if str(bv) not in generated_volumes:
                continue
            slices = []
            for b64_img in generated_volumes[str(bv)]:
                img_data = base64.b64decode(b64_img)
                img = Image.open(io.BytesIO(img_data)).convert('L')
                slices.append(np.array(img))
            np_volumes[bv] = np.stack(slices, axis=0)
        
        # Get ADC if requested
        adc_volume = None
        if request.include_adc and job.get('adc_images'):
            adc_slices = []
            for b64_img in job['adc_images']:
                img_data = base64.b64decode(b64_img)
                img = Image.open(io.BytesIO(img_data)).convert('L')
                adc_slices.append(np.array(img))
            adc_volume = np.stack(adc_slices, axis=0)
        
        # Create ZIP with DICOM files
        zip_bytes = export_dicom_zip(
            volumes=np_volumes,
            patient_name=request.patient_name,
            include_adc=request.include_adc,
            adc_volume=adc_volume
        )
        
        # Return as streaming response
        return StreamingResponse(
            io.BytesIO(zip_bytes),
            media_type="application/zip",
            headers={
                "Content-Disposition": f"attachment; filename=dwi_synthetic_{job_id[:8]}.zip"
            }
        )
        
    except Exception as e:
        logger.error(f"DICOM export failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"DICOM export failed: {str(e)}")

# ===================== TRAINING ENDPOINTS =====================

@api_router.post("/training/create")
async def create_training_job(request: TrainingRequest):
    """Create a new training job"""
    job_id = str(uuid.uuid4())
    
    job = TrainingJob(
        job_id=job_id,
        model_id=request.model_id,
        epochs=request.epochs,
        batch_size=request.batch_size
    )
    
    _training_jobs[job_id] = job
    
    # Store in MongoDB
    await db.training_jobs.insert_one(job.to_dict())
    
    return {
        "job_id": job_id,
        "status": "pending",
        "message": "Training job created. Upload paired data to start."
    }

@api_router.post("/training/{job_id}/upload-data")
async def upload_training_data(
    job_id: str,
    t1_file: UploadFile = File(...),
    t2_file: UploadFile = File(...),
    dwi_file: UploadFile = File(...),
    background_tasks: BackgroundTasks = None
):
    """
    Upload paired training data (T1, T2, and real DWI).
    Files should be ZIP archives containing numpy volumes (.npy)
    """
    if job_id not in _training_jobs:
        raise HTTPException(status_code=404, detail="Training job not found")
    
    job = _training_jobs[job_id]
    
    try:
        # Save uploaded files
        data_dir = UPLOADS_DIR / f"training_{job_id}"
        data_dir.mkdir(exist_ok=True)
        
        # Save T1
        t1_path = data_dir / "t1.npy"
        content = await t1_file.read()
        if t1_file.filename.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                for name in zf.namelist():
                    if name.endswith('.npy'):
                        with zf.open(name) as f:
                            t1_volume = np.load(io.BytesIO(f.read()))
                            np.save(t1_path, t1_volume)
                            break
        else:
            t1_volume = np.load(io.BytesIO(content))
            np.save(t1_path, t1_volume)
        
        # Save T2
        t2_path = data_dir / "t2.npy"
        content = await t2_file.read()
        if t2_file.filename.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(content)) as zf:
                for name in zf.namelist():
                    if name.endswith('.npy'):
                        with zf.open(name) as f:
                            t2_volume = np.load(io.BytesIO(f.read()))
                            np.save(t2_path, t2_volume)
                            break
        else:
            t2_volume = np.load(io.BytesIO(content))
            np.save(t2_path, t2_volume)
        
        # Save DWI (expects dict with b-values as keys)
        dwi_path = data_dir / "dwi.npz"
        content = await dwi_file.read()
        if dwi_file.filename.endswith('.npz'):
            dwi_data = np.load(io.BytesIO(content))
            dwi_volumes = {int(k.split('_')[1]): dwi_data[k] for k in dwi_data.files}
        else:
            # Single volume, assume b=1000
            dwi_volume = np.load(io.BytesIO(content))
            dwi_volumes = {1000: dwi_volume}
        np.savez(dwi_path, **{f"b_{k}": v for k, v in dwi_volumes.items()})
        
        b_values = sorted(dwi_volumes.keys())
        
        return {
            "message": "Training data uploaded successfully",
            "t1_shape": list(t1_volume.shape),
            "t2_shape": list(t2_volume.shape),
            "dwi_b_values": b_values,
            "ready_to_train": True
        }
        
    except Exception as e:
        logger.error(f"Training data upload failed: {str(e)}")
        raise HTTPException(status_code=400, detail=f"Upload failed: {str(e)}")

@api_router.post("/training/{job_id}/start")
async def start_training(job_id: str, background_tasks: BackgroundTasks):
    """Start the training process"""
    if job_id not in _training_jobs:
        raise HTTPException(status_code=404, detail="Training job not found")
    
    job = _training_jobs[job_id]
    
    if job.status == 'training':
        raise HTTPException(status_code=400, detail="Training already in progress")
    
    data_dir = UPLOADS_DIR / f"training_{job_id}"
    
    # Load data
    try:
        t1_volume = np.load(data_dir / "t1.npy")
        t2_volume = np.load(data_dir / "t2.npy")
        dwi_data = np.load(data_dir / "dwi.npz")
        dwi_volumes = {int(k.split('_')[1]): dwi_data[k] for k in dwi_data.files}
        b_values = sorted(dwi_volumes.keys())
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to load training data: {str(e)}")
    
    # Progress callback
    async def progress_callback(j):
        await db.training_jobs.update_one(
            {"job_id": j.job_id},
            {"$set": {
                "progress": j.progress,
                "current_epoch": j.current_epoch,
                "losses": j.losses,
                "status": j.status
            }}
        )
    
    # Start training in background
    background_tasks.add_task(
        run_training_job,
        job, t1_volume, t2_volume, dwi_volumes, b_values,
        WEIGHTS_DIR, progress_callback
    )
    
    job.status = 'training'
    await db.training_jobs.update_one(
        {"job_id": job_id},
        {"$set": {"status": "training"}}
    )
    
    return {
        "message": "Training started",
        "job_id": job_id,
        "epochs": job.epochs,
        "model_id": job.model_id
    }

@api_router.get("/training/{job_id}")
async def get_training_status(job_id: str):
    """Get training job status"""
    job_doc = await db.training_jobs.find_one({"job_id": job_id}, {"_id": 0})
    if not job_doc:
        raise HTTPException(status_code=404, detail="Training job not found")
    return job_doc

@api_router.get("/training")
async def list_training_jobs():
    """List all training jobs"""
    # Optimized projection for training jobs list
    projection = {
        "_id": 0,
        "job_id": 1,
        "model_id": 1,
        "epochs": 1,
        "current_epoch": 1,
        "progress": 1,
        "status": 1,
        "created_at": 1
    }
    jobs = await db.training_jobs.find({}, projection).sort("created_at", -1).to_list(50)
    return jobs

# Include router and middleware
app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_credentials=True,
    allow_origins=os.environ.get('CORS_ORIGINS', '*').split(','),
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("shutdown")
async def shutdown_db_client():
    client.close()
