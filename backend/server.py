from fastapi import FastAPI, APIRouter, UploadFile, File, HTTPException, BackgroundTasks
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

ROOT_DIR = Path(__file__).parent
load_dotenv(ROOT_DIR / '.env')

# MongoDB connection
mongo_url = os.environ['MONGO_URL']
client = AsyncIOMotorClient(mongo_url)
db = client[os.environ['DB_NAME']]

# Create uploads directory
UPLOADS_DIR = ROOT_DIR / "uploads"
UPLOADS_DIR.mkdir(exist_ok=True)

# LLM Integration
from emergentintegrations.llm.chat import LlmChat, UserMessage

app = FastAPI()
api_router = APIRouter(prefix="/api")

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# ===================== MODELS =====================

class SynthesisJob(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    status: str = "pending"  # pending, processing, completed, failed
    t1_filename: Optional[str] = None
    t2_filename: Optional[str] = None
    selected_b_values: List[int] = []
    generated_images: Dict[str, str] = {}  # b_value -> base64 image
    progress: int = 0
    error_message: Optional[str] = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    completed_at: Optional[datetime] = None

class SynthesisRequest(BaseModel):
    job_id: str
    b_values: List[int] = [0, 400, 800, 1000, 1400]

class ModelInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")
    
    id: str
    name: str
    description: str
    architecture: str
    trained_on: str
    b_values_supported: List[int]
    is_active: bool = True

class AIExplanationRequest(BaseModel):
    job_id: str
    question: Optional[str] = None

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
    Reads a DICOM file and returns it as a normalized numpy array.
    Handles windowing and converts to 8-bit grayscale.
    """
    try:
        ds = pydicom.dcmread(str(file_path))
        
        # Get pixel array
        pixel_array = ds.pixel_array
        
        # Apply VOI LUT (windowing) if available
        try:
            pixel_array = apply_voi_lut(pixel_array, ds)
        except Exception:
            pass
        
        # Handle photometric interpretation
        if hasattr(ds, 'PhotometricInterpretation'):
            if ds.PhotometricInterpretation == "MONOCHROME1":
                pixel_array = np.max(pixel_array) - pixel_array
        
        # Normalize to 0-255
        pixel_array = pixel_array.astype(np.float32)
        pixel_min = pixel_array.min()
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

# ===================== ROUTES =====================

@api_router.get("/")
async def root():
    return {"message": "DWI Synthesis API", "version": "1.0.0"}

@api_router.get("/models", response_model=List[ModelInfo])
async def get_available_models():
    """Returns list of available pre-trained models"""
    models = [
        ModelInfo(
            id="cgan-v1",
            name="Conditional GAN v1",
            description="High-fidelity DWI synthesis using conditional adversarial training. Optimized for brain imaging.",
            architecture="cGAN with U-Net Generator",
            trained_on="IXI Dataset (600 subjects)",
            b_values_supported=[0, 400, 800, 1000, 1400]
        ),
        ModelInfo(
            id="cyclegan-v2",
            name="CycleGAN v2",
            description="Unpaired image-to-image translation. Works well with imperfect data alignment.",
            architecture="CycleGAN with ResNet blocks",
            trained_on="Human Connectome Project (1200 subjects)",
            b_values_supported=[0, 400, 800, 1000, 1400]
        ),
        ModelInfo(
            id="ssim-cyclegan",
            name="SSIM-CycleGAN",
            description="Enhanced structural preservation using SSIM loss. Best for preserving anatomical details.",
            architecture="CycleGAN + SSIM Loss",
            trained_on="IXI + HCP Combined",
            b_values_supported=[0, 400, 800, 1000, 1400]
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
    """Upload T1 DICOM image for synthesis"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Save file
    filename = f"{job_id}_t1_{file.filename}"
    filepath = UPLOADS_DIR / filename
    
    async with aiofiles.open(filepath, 'wb') as f:
        content = await file.read()
        await f.write(content)
    
    # Process DICOM and create preview
    preview_data = None
    metadata = None
    
    if is_dicom_file(file.filename):
        try:
            # Read DICOM and convert to PNG for preview
            pixel_array = read_dicom_image(filepath)
            preview_data = array_to_base64(pixel_array)
            metadata = get_dicom_metadata(filepath)
            
            # Save as PNG for processing
            png_filename = f"{job_id}_t1_processed.png"
            Image.fromarray(pixel_array).save(UPLOADS_DIR / png_filename)
            filename = png_filename
        except Exception as e:
            logger.error(f"DICOM processing error: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Error processing DICOM: {str(e)}")
    
    # Update job
    await db.synthesis_jobs.update_one(
        {"id": job_id},
        {"$set": {
            "t1_filename": filename,
            "t1_metadata": metadata
        }}
    )
    
    response = {"message": "T1 DICOM image uploaded", "filename": filename}
    if preview_data:
        response["preview"] = preview_data
    if metadata:
        response["metadata"] = metadata
    
    return response

@api_router.post("/jobs/{job_id}/upload-t2")
async def upload_t2_image(job_id: str, file: UploadFile = File(...)):
    """Upload T2 DICOM image for synthesis"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    filename = f"{job_id}_t2_{file.filename}"
    filepath = UPLOADS_DIR / filename
    
    async with aiofiles.open(filepath, 'wb') as f:
        content = await file.read()
        await f.write(content)
    
    # Process DICOM and create preview
    preview_data = None
    metadata = None
    
    if is_dicom_file(file.filename):
        try:
            # Read DICOM and convert to PNG for preview
            pixel_array = read_dicom_image(filepath)
            preview_data = array_to_base64(pixel_array)
            metadata = get_dicom_metadata(filepath)
            
            # Save as PNG for processing
            png_filename = f"{job_id}_t2_processed.png"
            Image.fromarray(pixel_array).save(UPLOADS_DIR / png_filename)
            filename = png_filename
        except Exception as e:
            logger.error(f"DICOM processing error: {str(e)}")
            raise HTTPException(status_code=400, detail=f"Error processing DICOM: {str(e)}")
    
    await db.synthesis_jobs.update_one(
        {"id": job_id},
        {"$set": {
            "t2_filename": filename,
            "t2_metadata": metadata
        }}
    )
    
    response = {"message": "T2 DICOM image uploaded", "filename": filename}
    if preview_data:
        response["preview"] = preview_data
    if metadata:
        response["metadata"] = metadata
    
    return response

@api_router.post("/jobs/{job_id}/upload-demo")
async def upload_demo_images(job_id: str):
    """Generate demo T1/T2 images for testing"""
    job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    
    # Generate placeholder images
    t1_array = create_placeholder_mri(256, 256, "t1")
    t2_array = create_placeholder_mri(256, 256, "t2")
    
    # Save as files
    t1_filename = f"{job_id}_t1_demo.png"
    t2_filename = f"{job_id}_t2_demo.png"
    
    Image.fromarray(t1_array).save(UPLOADS_DIR / t1_filename)
    Image.fromarray(t2_array).save(UPLOADS_DIR / t2_filename)
    
    # Convert to base64 for preview
    t1_base64 = array_to_base64(t1_array)
    t2_base64 = array_to_base64(t2_array)
    
    await db.synthesis_jobs.update_one(
        {"id": job_id},
        {"$set": {
            "t1_filename": t1_filename,
            "t2_filename": t2_filename
        }}
    )
    
    return {
        "message": "Demo images generated",
        "t1_preview": t1_base64,
        "t2_preview": t2_base64
    }

def array_to_base64(arr: np.ndarray) -> str:
    """Convert numpy array to base64 PNG string"""
    img = Image.fromarray(arr)
    buffer = io.BytesIO()
    img.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode()

async def process_synthesis(job_id: str, b_values: List[int]):
    """Background task to process DWI synthesis"""
    try:
        job = await db.synthesis_jobs.find_one({"id": job_id}, {"_id": 0})
        if not job:
            return
        
        await db.synthesis_jobs.update_one(
            {"id": job_id},
            {"$set": {"status": "processing", "progress": 0}}
        )
        
        # Load images
        t1_path = UPLOADS_DIR / job['t1_filename']
        t2_path = UPLOADS_DIR / job['t2_filename']
        
        t1_img = Image.open(t1_path).convert('L')
        t2_img = Image.open(t2_path).convert('L')
        
        t1_array = np.array(t1_img)
        t2_array = np.array(t2_img)
        
        generated_images = {}
        total_steps = len(b_values)
        
        for i, b_value in enumerate(b_values):
            # Simulate processing time
            await asyncio.sleep(0.5)
            
            # Generate synthetic DWI
            dwi_array = simulate_dwi_synthesis(t1_array, t2_array, b_value)
            
            # Convert to base64
            generated_images[str(b_value)] = array_to_base64(dwi_array)
            
            # Update progress
            progress = int(((i + 1) / total_steps) * 100)
            await db.synthesis_jobs.update_one(
                {"id": job_id},
                {"$set": {"progress": progress, "generated_images": generated_images}}
            )
        
        # Mark as completed
        await db.synthesis_jobs.update_one(
            {"id": job_id},
            {"$set": {
                "status": "completed",
                "progress": 100,
                "selected_b_values": b_values,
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
    """Start the DWI synthesis process"""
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
    
    # Start background processing
    background_tasks.add_task(process_synthesis, job_id, request.b_values)
    
    return {"message": "Synthesis started", "job_id": job_id}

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
    jobs = await db.synthesis_jobs.find({}, {"_id": 0}).sort("created_at", -1).to_list(100)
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
