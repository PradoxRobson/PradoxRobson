# DWI Synthesis Application - PRD

## Original Problem Statement
Build a web application for synthetic DWI (Diffusion Weighted Imaging) generation from T1/T2 MRI sequences using deep learning (GANs). The application allows researchers and radiologists to:
- Upload T1 and T2 MRI DICOM images
- Select pre-trained GAN models
- Generate synthetic DWI images at multiple b-values (B0, B400, B800, B1000, B1400)
- Compare original vs generated images
- Get AI-powered explanations about the synthesis results

## User Personas
1. **Radiologist/Researcher** - Uses the app to generate synthetic DWI for research without needing actual DWI acquisitions
2. **Medical Imaging Scientist** - Tests different GAN architectures and b-values
3. **Clinical Educator** - Demonstrates DWI synthesis concepts to students

## Core Requirements (Static)
- [x] Upload T1/T2 images (DICOM format - .dcm, .dicom)
- [x] Select from multiple pre-trained GAN models
- [x] Generate DWI images at B0, B400, B800, B1000, B1400
- [x] Visual comparison of original vs synthetic images
- [x] Download generated images
- [x] Optional AI explanation of results

## What's Been Implemented (Jan 2026)
### Backend (FastAPI)
- `/api/models` - List available GAN models (cGAN v1, CycleGAN v2, SSIM-CycleGAN)
- `/api/jobs/create` - Create synthesis job
- `/api/jobs/{id}/upload-t1` & `/api/jobs/{id}/upload-t2` - DICOM image upload with pydicom processing
- `/api/jobs/{id}/upload-demo` - Generate demo MRI images
- `/api/jobs/{id}/synthesize` - Start DWI synthesis (background task)
- `/api/jobs/{id}` - Get job status and results
- `/api/ai/explain` - GPT-5.2 powered explanations
- `/api/datasets` - Public dataset information (IXI, HCP, OASIS)
- **DICOM Support**: pydicom library for reading .dcm/.dicom files with VOI LUT windowing and metadata extraction
- Simulated GAN model using mathematical diffusion attenuation formula

### Frontend (React + Shadcn UI)
- Swiss Brutalist dark theme optimized for radiology viewing
- Control Room grid layout with 3 panels
- Drag-and-drop upload zones for T1/T2 DICOM files
- DICOM metadata display (rows, columns, series description)
- B-value selector checkboxes
- Model selector dropdown
- Progress indicator during synthesis
- Image viewer with comparison slider
- AI Insights panel with explanations
- Technical information tabs (B-values, ADC, Clinical)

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
