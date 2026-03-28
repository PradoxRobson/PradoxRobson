# DWI Synthesis Application - PRD

## Original Problem Statement
Build a web application for synthetic DWI (Diffusion Weighted Imaging) generation from T1/T2 MRI sequences using deep learning (GANs). The application allows researchers and radiologists to:
- Upload T1 and T2 MRI DICOM images (single or series)
- Select pre-trained GAN models
- Generate synthetic DWI images at multiple b-values (B0, B400, B800, B1000, B1400)
- Navigate through 3D volumes slice by slice
- Compare original vs generated images
- Get AI-powered explanations about the synthesis results

## User Personas
1. **Radiologist/Researcher** - Uses the app to generate synthetic DWI for research without needing actual DWI acquisitions
2. **Medical Imaging Scientist** - Tests different GAN architectures and b-values
3. **Clinical Educator** - Demonstrates DWI synthesis concepts to students

## Core Requirements (Static)
- [x] Upload T1/T2 images (DICOM single file or ZIP series)
- [x] Support for 3D volumes (multiple slices)
- [x] Select from multiple pre-trained GAN models
- [x] Generate DWI images at B0, B400, B800, B1000, B1400
- [x] 3D slice navigation with slider
- [x] Visual comparison of original vs synthetic images
- [x] Download generated images
- [x] Optional AI explanation of results

## What's Been Implemented (Jan 2026)

### Backend (FastAPI + PyTorch)
**API Endpoints:**
- `/api/models` - List GAN models with weights_available status
- `/api/jobs/create` - Create synthesis job
- `/api/jobs/{id}/upload-t1` & `/api/jobs/{id}/upload-t2` - DICOM/ZIP upload
- `/api/jobs/{id}/upload-demo?num_slices=N` - Generate 3D demo volumes
- `/api/jobs/{id}/slice/{modality}/{index}` - Get specific slice preview
- `/api/jobs/{id}/synthesize` - Start 3D DWI synthesis with model selection
- `/api/jobs/{id}/dwi-slice/{b_value}/{index}` - Get generated DWI slice
- `/api/ai/explain` - GPT-5.2 powered explanations

**GAN Models (gan_models.py):**
- `UNetGenerator` - Conditional GAN with U-Net architecture, b-value conditioning
- `CycleGANGenerator` - CycleGAN with ResNet blocks for unpaired translation
- `PatchGANDiscriminator` - For adversarial training
- `DWISynthesisModel` - High-level wrapper with preprocessing/postprocessing
- Mathematical simulation fallback when weights not available

**DICOM Processing:**
- Single DICOM file support (.dcm, .dicom)
- DICOM series support via ZIP file upload
- VOI LUT windowing and normalization
- 3D volume storage as numpy arrays (.npy)

### Frontend (React + Shadcn UI)
- Swiss Brutalist dark theme for radiology
- Drag-and-drop upload for DICOM/ZIP
- Volume info display (T1: N slices, T2: N slices)
- B-value tabs for switching between generated images
- Slice navigation slider for 3D volumes
- Image comparison with slider overlay
- Model selector dropdown
- AI Insights panel

## Technical Architecture
```
[DICOM/ZIP Upload] → [pydicom processing] → [numpy 3D array]
                                               ↓
[GAN Model Selection] → [UNet/CycleGAN] → [3D DWI Volume]
      ↓                                        ↓
[weights/*.pth] (if available)           [per-slice base64]
      ↓                                        ↓
[Trained inference]                     [Slice navigation UI]
      OR
[Mathematical simulation]
```

## Prioritized Backlog

### P0 (Critical) - DONE
- [x] DICOM series support via ZIP
- [x] 3D volume synthesis
- [x] Slice navigation UI
- [x] GAN model architecture (PyTorch)

### P1 (Important)
- [ ] Pre-trained weights for GAN models (requires training on IXI/HCP datasets)
- [ ] ADC map calculation from multiple b-values
- [ ] DICOM export of generated images
- [ ] Batch processing for multiple subjects

### P2 (Nice to Have)
- [ ] Model training interface
- [ ] Quantitative metrics (SNR, SSIM vs real DWI)
- [ ] Multi-planar reconstruction (sagittal, coronal views)
- [ ] Collaborative annotations

## Notes
- **GAN models are SIMULATED** using mathematical diffusion attenuation when no weights (.pth) files are present
- For production use, train models on real paired T1/T2 + DWI datasets
- Clinical validation required before diagnostic use

## Prioritized Backlog

### P0 (Critical)
- [x] Core synthesis workflow - DONE
- [x] Image preview and download - DONE

### P1 (Important)
- [ ] NIFTI file parsing and 3D slice viewer
- [ ] ADC map calculation from multiple b-values
- [ ] Batch processing for multiple subjects
- [ ] History of previous synthesis jobs

### P2 (Nice to Have)
- [ ] Integration with actual pre-trained GAN models (requires PyTorch)
- [ ] DICOM export format
- [ ] Collaborative annotations
- [ ] Dataset browser and download helper
- [ ] Quantitative metrics (SNR, SSIM vs real DWI)

## Next Tasks
1. Implement NIFTI file viewer with slice navigation
2. Add ADC map calculation
3. Connect to actual trained GAN models (requires ML infrastructure)
4. Add user authentication for job history persistence

## Technical Notes
- DWI synthesis is currently **SIMULATED** using mathematical transformations (exponential attenuation based on b-value)
- For clinical use, must integrate actual trained GAN models and validate against real DWI acquisitions
- LLM integration uses EMERGENT_LLM_KEY with GPT-5.2
