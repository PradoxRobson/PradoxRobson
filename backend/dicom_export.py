"""
DICOM Export Module for DWI Synthesis.

Converts generated images back to DICOM format with proper metadata.
Supports:
- Single image export
- Series export (multiple slices)
- ZIP archive of DICOM series
"""

import pydicom
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import generate_uid, ExplicitVRLittleEndian
from pydicom.sequence import Sequence
import numpy as np
from pathlib import Path
from datetime import datetime
import tempfile
import zipfile
import io
import base64
from typing import Dict, List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)

# Standard DICOM UIDs
MR_IMAGE_STORAGE = '1.2.840.10008.5.1.4.1.1.4'
IMPLEMENTATION_UID = '1.2.276.0.7230010.3.0.3.6.4'


def create_dicom_from_array(
    pixel_array: np.ndarray,
    series_uid: str,
    study_uid: str,
    sop_instance_uid: str,
    instance_number: int = 1,
    b_value: int = 0,
    slice_location: float = 0.0,
    patient_name: str = "DWI_Synthetic",
    patient_id: str = "DWI001",
    study_description: str = "Synthetic DWI Study",
    series_description: str = "Synthetic DWI",
    modality: str = "MR",
    rows: Optional[int] = None,
    columns: Optional[int] = None,
    pixel_spacing: Tuple[float, float] = (1.0, 1.0),
    slice_thickness: float = 5.0,
) -> FileDataset:
    """
    Create a DICOM file from a numpy array.
    
    Args:
        pixel_array: 2D numpy array (H, W) with pixel data
        series_uid: Series Instance UID
        study_uid: Study Instance UID
        sop_instance_uid: SOP Instance UID
        instance_number: Instance number in series
        b_value: Diffusion b-value
        slice_location: Slice location in mm
        patient_name: Patient name
        patient_id: Patient ID
        study_description: Study description
        series_description: Series description
        modality: DICOM modality (default: MR)
        rows: Number of rows (default: from array)
        columns: Number of columns (default: from array)
        pixel_spacing: Pixel spacing [row, column] in mm
        slice_thickness: Slice thickness in mm
    
    Returns:
        DICOM FileDataset object
    """
    # Ensure array is 2D and uint16
    if pixel_array.ndim != 2:
        raise ValueError("pixel_array must be 2D")
    
    if pixel_array.dtype != np.uint16:
        # Normalize and convert
        arr_float = pixel_array.astype(np.float64)
        arr_norm = (arr_float - arr_float.min()) / (arr_float.max() - arr_float.min() + 1e-8)
        pixel_array = (arr_norm * 65535).astype(np.uint16)
    
    rows = rows or pixel_array.shape[0]
    columns = columns or pixel_array.shape[1]
    
    # Create file meta
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = MR_IMAGE_STORAGE
    file_meta.MediaStorageSOPInstanceUID = sop_instance_uid
    file_meta.ImplementationClassUID = IMPLEMENTATION_UID
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    
    # Create dataset
    ds = FileDataset(None, {}, file_meta=file_meta, preamble=b"\0" * 128)
    
    # Patient Module
    ds.PatientName = patient_name
    ds.PatientID = patient_id
    ds.PatientBirthDate = ""
    ds.PatientSex = ""
    
    # General Study Module
    ds.StudyInstanceUID = study_uid
    ds.StudyDate = datetime.now().strftime("%Y%m%d")
    ds.StudyTime = datetime.now().strftime("%H%M%S")
    ds.AccessionNumber = ""
    ds.ReferringPhysicianName = ""
    ds.StudyID = "1"
    ds.StudyDescription = study_description
    
    # General Series Module
    ds.SeriesInstanceUID = series_uid
    ds.SeriesNumber = 1
    ds.Modality = modality
    ds.SeriesDescription = series_description
    ds.BodyPartExamined = "BRAIN"
    
    # Frame of Reference Module
    ds.FrameOfReferenceUID = generate_uid()
    ds.PositionReferenceIndicator = ""
    
    # General Equipment Module
    ds.Manufacturer = "DWI Synthesis App"
    ds.InstitutionName = "Synthetic Generation"
    ds.StationName = "DWISYN01"
    ds.ManufacturerModelName = "GAN-cGAN"
    ds.SoftwareVersions = "1.0"
    
    # General Image Module
    ds.InstanceNumber = instance_number
    ds.ContentDate = datetime.now().strftime("%Y%m%d")
    ds.ContentTime = datetime.now().strftime("%H%M%S")
    ds.ImageType = ["DERIVED", "PRIMARY", "DIFFUSION", "NONE"]
    ds.AcquisitionNumber = 1
    
    # Image Plane Module
    ds.SliceThickness = slice_thickness
    ds.SliceLocation = slice_location
    ds.ImagePositionPatient = [0.0, 0.0, slice_location]
    ds.ImageOrientationPatient = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
    ds.PixelSpacing = list(pixel_spacing)
    
    # Image Pixel Module
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows = rows
    ds.Columns = columns
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0
    ds.PixelData = pixel_array.tobytes()
    
    # MR Diffusion Sequence (for DWI-specific info)
    ds.DiffusionBValue = b_value
    
    # SOP Common Module
    ds.SOPClassUID = MR_IMAGE_STORAGE
    ds.SOPInstanceUID = sop_instance_uid
    
    # Set specific character set
    ds.SpecificCharacterSet = "ISO_IR 100"
    
    return ds


def export_single_dicom(
    pixel_array: np.ndarray,
    b_value: int = 0,
    patient_name: str = "DWI_Synthetic",
    series_description: str = "Synthetic DWI"
) -> bytes:
    """
    Export a single image as DICOM bytes.
    
    Args:
        pixel_array: 2D numpy array
        b_value: B-value for this image
        patient_name: Patient name
        series_description: Series description
    
    Returns:
        DICOM file as bytes
    """
    series_uid = generate_uid()
    study_uid = generate_uid()
    sop_uid = generate_uid()
    
    ds = create_dicom_from_array(
        pixel_array=pixel_array,
        series_uid=series_uid,
        study_uid=study_uid,
        sop_instance_uid=sop_uid,
        instance_number=1,
        b_value=b_value,
        patient_name=patient_name,
        series_description=f"{series_description} B{b_value}"
    )
    
    buffer = io.BytesIO()
    ds.save_as(buffer)
    buffer.seek(0)
    return buffer.read()


def export_dicom_series(
    volume: np.ndarray,
    b_value: int = 0,
    patient_name: str = "DWI_Synthetic",
    series_description: str = "Synthetic DWI",
    slice_thickness: float = 5.0
) -> List[bytes]:
    """
    Export a 3D volume as a series of DICOM files.
    
    Args:
        volume: 3D numpy array (D, H, W)
        b_value: B-value for this series
        patient_name: Patient name
        series_description: Series description
        slice_thickness: Slice thickness in mm
    
    Returns:
        List of DICOM files as bytes
    """
    n_slices = volume.shape[0]
    series_uid = generate_uid()
    study_uid = generate_uid()
    
    dicom_files = []
    
    for i in range(n_slices):
        sop_uid = generate_uid()
        slice_location = i * slice_thickness
        
        ds = create_dicom_from_array(
            pixel_array=volume[i],
            series_uid=series_uid,
            study_uid=study_uid,
            sop_instance_uid=sop_uid,
            instance_number=i + 1,
            b_value=b_value,
            slice_location=slice_location,
            patient_name=patient_name,
            series_description=f"{series_description} B{b_value}",
            slice_thickness=slice_thickness
        )
        
        buffer = io.BytesIO()
        ds.save_as(buffer)
        buffer.seek(0)
        dicom_files.append(buffer.read())
    
    return dicom_files


def export_dicom_zip(
    volumes: Dict[int, np.ndarray],
    patient_name: str = "DWI_Synthetic",
    include_adc: bool = False,
    adc_volume: Optional[np.ndarray] = None
) -> bytes:
    """
    Export multiple b-value series as a ZIP archive.
    
    Args:
        volumes: Dict mapping b-value -> 3D volume
        patient_name: Patient name
        include_adc: Whether to include ADC map
        adc_volume: ADC volume (if include_adc is True)
    
    Returns:
        ZIP file as bytes
    """
    buffer = io.BytesIO()
    
    with zipfile.ZipFile(buffer, 'w', zipfile.ZIP_DEFLATED) as zf:
        for b_value, volume in volumes.items():
            series_files = export_dicom_series(
                volume=volume,
                b_value=b_value,
                patient_name=patient_name,
                series_description=f"Synthetic DWI B{b_value}"
            )
            
            folder_name = f"DWI_B{b_value}"
            for i, dcm_bytes in enumerate(series_files):
                filename = f"{folder_name}/IM_{i+1:04d}.dcm"
                zf.writestr(filename, dcm_bytes)
        
        # Add ADC map if requested
        if include_adc and adc_volume is not None:
            # Convert ADC to displayable format (scale by 10^6 for integer storage)
            adc_scaled = (adc_volume * 1e6).astype(np.uint16)
            
            adc_files = export_dicom_series(
                volume=adc_scaled,
                b_value=0,  # ADC doesn't have a b-value
                patient_name=patient_name,
                series_description="ADC Map (x10^-6 mm2/s)"
            )
            
            for i, dcm_bytes in enumerate(adc_files):
                filename = f"ADC_MAP/IM_{i+1:04d}.dcm"
                zf.writestr(filename, dcm_bytes)
    
    buffer.seek(0)
    return buffer.read()


def dicom_to_base64(dcm_bytes: bytes) -> str:
    """Convert DICOM bytes to base64 string."""
    return base64.b64encode(dcm_bytes).decode('utf-8')


def base64_to_dicom(b64_string: str) -> bytes:
    """Convert base64 string to DICOM bytes."""
    return base64.b64decode(b64_string)
