import requests
import sys
import time
import os
import tempfile
import pydicom
import numpy as np
from datetime import datetime
from pathlib import Path

class DWISynthesisAPITester:
    def __init__(self, base_url="https://bvalue-generator.preview.emergentagent.com/api"):
        self.base_url = base_url
        self.tests_run = 0
        self.tests_passed = 0
        self.job_id = None

    def run_test(self, name, method, endpoint, expected_status, data=None, files=None):
        """Run a single API test"""
        url = f"{self.base_url}/{endpoint}"
        headers = {'Content-Type': 'application/json'} if not files else {}

        self.tests_run += 1
        print(f"\n🔍 Testing {name}...")
        print(f"   URL: {url}")
        
        try:
            if method == 'GET':
                response = requests.get(url, headers=headers)
            elif method == 'POST':
                if files:
                    response = requests.post(url, files=files)
                else:
                    response = requests.post(url, json=data, headers=headers)

            success = response.status_code == expected_status
            if success:
                self.tests_passed += 1
                print(f"✅ Passed - Status: {response.status_code}")
                try:
                    response_data = response.json()
                    print(f"   Response: {response_data}")
                    return True, response_data
                except:
                    return True, {}
            else:
                print(f"❌ Failed - Expected {expected_status}, got {response.status_code}")
                try:
                    error_data = response.json()
                    print(f"   Error: {error_data}")
                except:
                    print(f"   Error: {response.text}")
                return False, {}

        except Exception as e:
            print(f"❌ Failed - Error: {str(e)}")
            return False, {}

    def test_api_root(self):
        """Test API root endpoint"""
        success, response = self.run_test(
            "API Root",
            "GET",
            "",
            200
        )
        return success

    def test_get_models(self):
        """Test getting available models and verify weights_available field"""
        success, response = self.run_test(
            "Get Models",
            "GET",
            "models",
            200
        )
        if success and isinstance(response, list) and len(response) > 0:
            print(f"   Found {len(response)} models")
            for model in response:
                print(f"   - {model.get('name', 'Unknown')}: {model.get('id', 'No ID')}")
                weights_available = model.get('weights_available', None)
                if weights_available is not None:
                    print(f"     Weights available: {weights_available}")
                else:
                    print(f"     ❌ Missing weights_available field")
                    return False
        return success

    def test_create_job(self):
        """Test creating a synthesis job"""
        success, response = self.run_test(
            "Create Job",
            "POST",
            "jobs/create",
            200
        )
        if success and 'job_id' in response:
            self.job_id = response['job_id']
            print(f"   Created job: {self.job_id}")
        return success

    def test_upload_demo_images(self):
        """Test generating demo images with 3D volume (10 slices)"""
        if not self.job_id:
            print("❌ No job ID available for demo images test")
            return False
            
        success, response = self.run_test(
            "Upload Demo Images (3D Volume)",
            "POST",
            f"jobs/{self.job_id}/upload-demo?num_slices=10",
            200
        )
        if success:
            print("   Demo 3D volume generated successfully")
            print(f"   T1 slices: {response.get('num_slices', 'N/A')}")
            print(f"   T2 slices: {response.get('num_slices', 'N/A')}")
            print(f"   Current slice: {response.get('current_slice', 'N/A')}")
        return success

    def test_start_synthesis(self):
        """Test starting DWI synthesis with model_id parameter"""
        if not self.job_id:
            print("❌ No job ID available for synthesis test")
            return False
            
        success, response = self.run_test(
            "Start Synthesis with Model ID",
            "POST",
            f"jobs/{self.job_id}/synthesize",
            200,
            data={
                "job_id": self.job_id,
                "b_values": [0, 400, 800, 1000, 1400],
                "model_id": "cgan-v1"
            }
        )
        if success:
            print(f"   Model used: {response.get('model', 'N/A')}")
            print(f"   B-values: {response.get('b_values', 'N/A')}")
        return success

    def test_get_job_status(self):
        """Test getting job status and wait for completion"""
        if not self.job_id:
            print("❌ No job ID available for status test")
            return False
            
        print(f"\n🔍 Testing Job Status and waiting for completion...")
        
        # Poll for completion
        max_attempts = 30  # 30 seconds max
        for attempt in range(max_attempts):
            success, response = self.run_test(
                f"Get Job Status (attempt {attempt + 1})",
                "GET",
                f"jobs/{self.job_id}",
                200
            )
            
            if not success:
                return False
                
            status = response.get('status', 'unknown')
            progress = response.get('progress', 0)
            
            print(f"   Status: {status}, Progress: {progress}%")
            
            if status == 'completed':
                print("✅ Job completed successfully!")
                generated_images = response.get('generated_images', {})
                print(f"   Generated {len(generated_images)} images")
                for b_value in generated_images:
                    print(f"   - B{b_value}: Image generated")
                return True
            elif status == 'failed':
                error_msg = response.get('error_message', 'Unknown error')
                print(f"❌ Job failed: {error_msg}")
                return False
            elif status == 'processing':
                print(f"   Processing... {progress}%")
                time.sleep(1)  # Wait 1 second before next check
            else:
                print(f"   Status: {status}")
                time.sleep(1)
        
        print("❌ Job did not complete within timeout")
        return False

    def test_ai_explanation(self):
        """Test AI explanation endpoint"""
        if not self.job_id:
            print("❌ No job ID available for AI explanation test")
            return False
            
        success, response = self.run_test(
            "AI Explanation",
            "POST",
            "ai/explain",
            200,
            data={
                "job_id": self.job_id,
                "question": "Explain the DWI synthesis results"
            }
        )
        if success and 'explanation' in response:
            explanation = response['explanation']
            print(f"   AI Explanation length: {len(explanation)} characters")
            if len(explanation) > 50:
                print(f"   Preview: {explanation[:100]}...")
        return success

    def test_list_jobs(self):
        """Test listing all jobs"""
        success, response = self.run_test(
            "List Jobs",
            "GET",
            "jobs",
            200
        )
        if success and isinstance(response, list):
            print(f"   Found {len(response)} total jobs")
        return success

    def create_test_dicom(self, modality="MR", rows=256, columns=256):
        """Create a test DICOM file for testing"""
        # Create a simple test image
        pixel_array = np.random.randint(0, 4096, (rows, columns), dtype=np.uint16)
        
        # Create DICOM dataset
        ds = pydicom.Dataset()
        ds.PatientName = "Test^Patient"
        ds.PatientID = "TEST001"
        ds.StudyDate = "20250101"
        ds.Modality = modality
        ds.SeriesDescription = f"Test {modality} Series"
        ds.Rows = rows
        ds.Columns = columns
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.PixelSpacing = [1.0, 1.0]
        ds.SliceThickness = 5.0
        
        # Add required UIDs
        ds.SOPClassUID = "1.2.840.10008.5.1.4.1.1.4"  # MR Image Storage
        ds.SOPInstanceUID = pydicom.uid.generate_uid()
        ds.StudyInstanceUID = pydicom.uid.generate_uid()
        ds.SeriesInstanceUID = pydicom.uid.generate_uid()
        
        ds.PixelData = pixel_array.tobytes()
        
        return ds

    def test_upload_dicom_t1(self):
        """Test uploading T1 DICOM file"""
        if not self.job_id:
            print("❌ No job ID available for T1 DICOM upload test")
            return False

        # Create test DICOM file
        ds = self.create_test_dicom("MR", 256, 256)
        ds.SeriesDescription = "Test T1 DICOM Series"
        
        with tempfile.NamedTemporaryFile(suffix='.dcm', delete=False) as tmp_file:
            ds.save_as(tmp_file.name)
            
            with open(tmp_file.name, 'rb') as f:
                files = {'file': ('test_t1.dcm', f, 'application/dicom')}
                success, response = self.run_test(
                    "Upload T1 DICOM",
                    "POST",
                    f"jobs/{self.job_id}/upload-t1",
                    200,
                    files=files
                )
            
            # Clean up
            os.unlink(tmp_file.name)
        
        if success:
            print(f"   T1 filename: {response.get('filename', 'N/A')}")
            if 'metadata' in response:
                metadata = response['metadata']
                print(f"   DICOM metadata: {metadata.get('rows', 'N/A')}x{metadata.get('columns', 'N/A')}")
                print(f"   Series: {metadata.get('series_description', 'N/A')}")
                print(f"   Patient ID: {metadata.get('patient_id', 'N/A')}")
            if 'preview' in response:
                print("   ✅ Preview image generated from DICOM")
        
        return success

    def test_upload_dicom_t2(self):
        """Test uploading T2 DICOM file"""
        if not self.job_id:
            print("❌ No job ID available for T2 DICOM upload test")
            return False

        # Create test DICOM file
        ds = self.create_test_dicom("MR", 256, 256)
        ds.SeriesDescription = "Test T2 DICOM Series"
        
        with tempfile.NamedTemporaryFile(suffix='.dcm', delete=False) as tmp_file:
            ds.save_as(tmp_file.name)
            
            with open(tmp_file.name, 'rb') as f:
                files = {'file': ('test_t2.dcm', f, 'application/dicom')}
                success, response = self.run_test(
                    "Upload T2 DICOM",
                    "POST",
                    f"jobs/{self.job_id}/upload-t2",
                    200,
                    files=files
                )
            
            # Clean up
            os.unlink(tmp_file.name)
        
        if success:
            print(f"   T2 filename: {response.get('filename', 'N/A')}")
            if 'metadata' in response:
                metadata = response['metadata']
                print(f"   DICOM metadata: {metadata.get('rows', 'N/A')}x{metadata.get('columns', 'N/A')}")
                print(f"   Series: {metadata.get('series_description', 'N/A')}")
                print(f"   Patient ID: {metadata.get('patient_id', 'N/A')}")
            if 'preview' in response:
                print("   ✅ Preview image generated from DICOM")
        
        return success

    def test_invalid_dicom_upload(self):
        """Test uploading invalid DICOM file"""
        if not self.job_id:
            print("❌ No job ID available for invalid DICOM test")
            return False

        # Create a fake DICOM file (just text)
        with tempfile.NamedTemporaryFile(suffix='.dcm', delete=False) as tmp_file:
            tmp_file.write(b"This is not a DICOM file")
            tmp_file.flush()
            
            with open(tmp_file.name, 'rb') as f:
                files = {'file': ('invalid.dcm', f, 'application/dicom')}
                success, response = self.run_test(
                    "Upload Invalid DICOM",
                    "POST",
                    f"jobs/{self.job_id}/upload-t1",
                    400  # Expecting error
                )
            
            # Clean up
            os.unlink(tmp_file.name)
        
        if success:
            print("   ✅ Invalid DICOM properly rejected")
        
        return success

    def test_dicom_metadata_extraction(self):
        """Test DICOM metadata extraction by checking job status"""
        if not self.job_id:
            print("❌ No job ID available for metadata test")
            return False

        success, response = self.run_test(
            "Check DICOM Metadata",
            "GET",
            f"jobs/{self.job_id}",
            200
        )
        
        if success:
            t1_metadata = response.get('t1_metadata')
            t2_metadata = response.get('t2_metadata')
            
            if t1_metadata:
                print("   ✅ T1 DICOM metadata extracted:")
                print(f"      - Patient ID: {t1_metadata.get('patient_id', 'N/A')}")
                print(f"      - Dimensions: {t1_metadata.get('rows', 'N/A')}x{t1_metadata.get('columns', 'N/A')}")
                print(f"      - Series: {t1_metadata.get('series_description', 'N/A')}")
                print(f"      - Modality: {t1_metadata.get('modality', 'N/A')}")
            
            if t2_metadata:
                print("   ✅ T2 DICOM metadata extracted:")
                print(f"      - Patient ID: {t2_metadata.get('patient_id', 'N/A')}")
                print(f"      - Dimensions: {t2_metadata.get('rows', 'N/A')}x{t2_metadata.get('columns', 'N/A')}")
                print(f"      - Series: {t2_metadata.get('series_description', 'N/A')}")
                print(f"      - Modality: {t2_metadata.get('modality', 'N/A')}")
            
            if not t1_metadata and not t2_metadata:
                print("   ⚠️ No DICOM metadata found")
                return False
        
        return success

    def test_dicom_synthesis_workflow(self):
        """Test complete DICOM synthesis workflow"""
        if not self.job_id:
            print("❌ No job ID available for DICOM synthesis workflow test")
            return False

        # Start synthesis with DICOM images
        success, response = self.run_test(
            "Start DICOM Synthesis",
            "POST",
            f"jobs/{self.job_id}/synthesize",
            200,
            data={
                "job_id": self.job_id,
                "b_values": [0, 400, 800, 1000]
            }
        )
        
        if not success:
            return False

        # Monitor progress
        print("   Monitoring DICOM synthesis progress...")
        max_wait = 30
        start_time = time.time()
        
        while time.time() - start_time < max_wait:
            success, response = self.run_test(
                "Check DICOM Synthesis Progress",
                "GET",
                f"jobs/{self.job_id}",
                200
            )
            
            if success:
                status = response.get('status', 'unknown')
                progress = response.get('progress', 0)
                print(f"      Status: {status}, Progress: {progress}%")
                
                if status == 'completed':
                    generated_images = response.get('generated_images', {})
                    print(f"   ✅ DICOM synthesis completed! Generated {len(generated_images)} images")
                    for b_value in generated_images:
                        print(f"      - B{b_value} image generated from DICOM input")
                    return True
                elif status == 'failed':
                    error_msg = response.get('error_message', 'Unknown error')
                    print(f"   ❌ DICOM synthesis failed: {error_msg}")
                    return False
                
                time.sleep(2)
            else:
                break
        
        print(f"   ⚠️ DICOM synthesis did not complete within {max_wait} seconds")
        return False

    def test_slice_navigation(self):
        """Test slice navigation endpoints for T1/T2 volumes"""
        if not self.job_id:
            print("❌ No job ID available for slice navigation test")
            return False
        
        # Test T1 slice retrieval
        success, response = self.run_test(
            "Get T1 Slice 0",
            "GET",
            f"jobs/{self.job_id}/slice/t1/0",
            200
        )
        if success:
            print(f"   T1 slice 0: {response.get('slice_index', 'N/A')}/{response.get('total_slices', 'N/A')}")
            if 'preview' in response:
                print("   ✅ T1 slice preview generated")
        
        # Test T2 slice retrieval
        success2, response2 = self.run_test(
            "Get T2 Slice 0",
            "GET",
            f"jobs/{self.job_id}/slice/t2/0",
            200
        )
        if success2:
            print(f"   T2 slice 0: {response2.get('slice_index', 'N/A')}/{response2.get('total_slices', 'N/A')}")
            if 'preview' in response2:
                print("   ✅ T2 slice preview generated")
        
        # Test middle slice if volume has multiple slices
        if response.get('total_slices', 1) > 1:
            middle_slice = response.get('total_slices', 1) // 2
            success3, response3 = self.run_test(
                f"Get T1 Slice {middle_slice}",
                "GET",
                f"jobs/{self.job_id}/slice/t1/{middle_slice}",
                200
            )
            if success3:
                print(f"   T1 middle slice: {response3.get('slice_index', 'N/A')}/{response3.get('total_slices', 'N/A')}")
        
        return success and success2

    def test_dwi_slice_navigation(self):
        """Test DWI slice navigation after synthesis"""
        if not self.job_id:
            print("❌ No job ID available for DWI slice navigation test")
            return False
        
        # Test DWI slice retrieval for different b-values
        b_values = [0, 400, 800, 1000, 1400]
        all_success = True
        
        for b_value in b_values:
            success, response = self.run_test(
                f"Get DWI B{b_value} Slice 0",
                "GET",
                f"jobs/{self.job_id}/dwi-slice/{b_value}/0",
                200
            )
            if success:
                print(f"   DWI B{b_value} slice 0: {response.get('slice_index', 'N/A')}/{response.get('total_slices', 'N/A')}")
                if 'preview' in response:
                    print(f"   ✅ DWI B{b_value} slice preview generated")
            else:
                all_success = False
                print(f"   ❌ Failed to get DWI B{b_value} slice")
        
        return all_success

def main():
    print("🧠 DWI Synthesis API Testing with DICOM Support")
    print("=" * 60)
    
    tester = DWISynthesisAPITester()
    
    # Test sequence
    tests = [
        ("API Root", tester.test_api_root),
        ("Get Models (verify weights_available)", tester.test_get_models),
        ("Create Job", tester.test_create_job),
        ("Upload Demo Images (3D Volume)", tester.test_upload_demo_images),
        ("Test Slice Navigation", tester.test_slice_navigation),
        ("Start Synthesis (with model_id)", tester.test_start_synthesis),
        ("Get Job Status (with completion wait)", tester.test_get_job_status),
        ("Test DWI Slice Navigation", tester.test_dwi_slice_navigation),
        ("AI Explanation", tester.test_ai_explanation),
        ("List Jobs", tester.test_list_jobs),
    ]
    
    # DICOM-specific tests
    dicom_tests = [
        ("Create Job for DICOM", tester.test_create_job),
        ("Upload T1 DICOM", tester.test_upload_dicom_t1),
        ("Upload T2 DICOM", tester.test_upload_dicom_t2),
        ("Check DICOM Metadata", tester.test_dicom_metadata_extraction),
        ("Invalid DICOM Upload", tester.test_invalid_dicom_upload),
        ("DICOM Synthesis Workflow", tester.test_dicom_synthesis_workflow),
    ]
    
    failed_tests = []
    
    print("\n📡 BASIC API & DEMO TESTS")
    for test_name, test_func in tests:
        try:
            if not test_func():
                failed_tests.append(test_name)
        except Exception as e:
            print(f"❌ {test_name} crashed: {str(e)}")
            failed_tests.append(test_name)
    
    print("\n🏥 DICOM-SPECIFIC TESTS")
    for test_name, test_func in dicom_tests:
        try:
            if not test_func():
                failed_tests.append(test_name)
        except Exception as e:
            print(f"❌ {test_name} crashed: {str(e)}")
            failed_tests.append(test_name)
    
    # Print results
    print("\n" + "=" * 60)
    print(f"📊 Test Results: {tester.tests_passed}/{tester.tests_run} passed")
    
    if failed_tests:
        print(f"\n❌ Failed tests:")
        for test in failed_tests:
            print(f"   - {test}")
        return 1
    else:
        print("\n✅ All tests passed!")
        return 0

if __name__ == "__main__":
    sys.exit(main())