# DWI Synthesis Application - PRD

## Original Problem Statement
Build a web application for synthetic DWI (Diffusion Weighted Imaging) generation from T1/T2 MRI sequences using deep learning (GANs). Features include 3D volume support, slice navigation, ADC map calculation, DICOM export, and model training interface.

## User Personas
1. **Radiologist/Researcher** - Uses the app to generate synthetic DWI for research
2. **Medical Imaging Scientist** - Trains custom GAN models, analyzes ADC maps
3. **Clinical Educator** - Demonstrates DWI synthesis concepts

## Core Requirements - ALL IMPLEMENTED ✓
- [x] Upload T1/T2 images (DICOM single file or ZIP series)
- [x] Support for 3D volumes (multiple slices)
- [x] Select from multiple pre-trained GAN models
- [x] Generate DWI images at B0, B400, B800, B1000, B1400
- [x] 3D slice navigation with slider
- [x] Visual comparison of original vs synthetic images
- [x] Download generated images
- [x] Optional AI explanation of results (GPT-5.2)
- [x] **ADC Map Calculation** from multiple b-values
- [x] **DICOM Export** with proper metadata
- [x] **Model Training Interface** for custom datasets

## What's Been Implemented (Jan 2026)

### Backend (FastAPI + PyTorch)

**Core API Endpoints:**
- `/api/models` - List GAN models with weights_available status
- `/api/jobs/create` - Create synthesis job
- `/api/jobs/{id}/upload-t1` & `/api/jobs/{id}/upload-t2` - DICOM/ZIP upload
- `/api/jobs/{id}/upload-demo?num_slices=N` - Generate 3D demo volumes
- `/api/jobs/{id}/slice/{modality}/{index}` - Get specific slice preview
- `/api/jobs/{id}/synthesize` - Start 3D DWI synthesis
- `/api/jobs/{id}/dwi-slice/{b_value}/{index}` - Get generated DWI slice
- `/api/ai/explain` - GPT-5.2 powered explanations

**NEW - ADC Calculation:**
- `/api/jobs/{id}/calculate-adc` - Calculate ADC from multiple b-values
- `/api/jobs/{id}/adc-slice/{index}` - Get ADC slice
- Multi-point linear regression: ln(S) = ln(S0) - b × ADC
- Tissue classification (restricted, normal, elevated)
- Clinical interpretation

**NEW - DICOM Export:**
- `/api/jobs/{id}/export-dicom` - Export as ZIP with DICOM series
- Proper DICOM metadata (PatientID, SeriesDescription, etc.)
- Optional ADC map inclusion
- Per-b-value folder organization

**NEW - Training Interface:**
- `/api/training/create` - Create training job
- `/api/training/{id}/upload-data` - Upload paired T1/T2/DWI data
- `/api/training/{id}/start` - Start training
- `/api/training/{id}` - Get training status
- Combined loss: L1 + SSIM + Adversarial
- Progress tracking with loss monitoring

**GAN Models (gan_models.py):**
- `UNetGenerator` - cGAN with b-value conditioning
- `CycleGANGenerator` - ResNet blocks for unpaired translation
- `PatchGANDiscriminator` - For adversarial training
- `DWISynthesisModel` - High-level wrapper

**Modules:**
- `adc_calculator.py` - ADC map computation and analysis
- `dicom_export.py` - DICOM file generation
- `training.py` - Model training with loss functions

### Frontend (React + Shadcn UI)

**Interface Features:**
- Mode tabs: Síntese / Treinamento
- Upload zones for DICOM/ZIP with series detection
- B-value checkboxes with slice count display
- 3D slice navigation slider
- ADC Panel with statistics and tissue distribution
- DICOM export button in header
- Training panel with:
  - Model selection
  - Epochs/batch size configuration
  - Paired data upload (T1, T2, DWI)
  - Training progress with loss monitoring

## Technical Architecture
```
[DICOM/ZIP] → [pydicom] → [numpy 3D] → [GAN Model] → [DWI Volume]
                                           ↓
                                      [ADC Calculator]
                                           ↓
                                      [DICOM Export]

[Training Data] → [DataLoader] → [GANTrainer] → [weights/*.pth]
```

## Prioritized Backlog

### P0 (Critical) - ALL DONE ✓
- [x] DICOM series support
- [x] 3D volume synthesis
- [x] Slice navigation
- [x] GAN models (PyTorch)
- [x] ADC calculation
- [x] DICOM export
- [x] Training interface

### P1 (Important)
- [ ] Pre-trained weights from real datasets (IXI/HCP)
- [ ] Multi-planar reconstruction (sagittal, coronal)
- [ ] Batch processing for multiple subjects
- [ ] Training data augmentation

### P2 (Nice to Have)
- [ ] Quantitative validation metrics (SSIM vs real DWI)
- [ ] Cloud-based training with GPU
- [ ] DICOM server integration (PACS)
- [ ] ROI-based ADC statistics

## Notes
- **GAN models use SIMULATED synthesis** when no weights (.pth) files present
- Training requires paired data in numpy format (.npy, .npz)
- ADC values in mm²/s (displayed as ×10⁻⁶)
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
