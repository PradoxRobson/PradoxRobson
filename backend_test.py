import requests
import sys
import time
from datetime import datetime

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
        """Test getting available models"""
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
        """Test generating demo images"""
        if not self.job_id:
            print("❌ No job ID available for demo images test")
            return False
            
        success, response = self.run_test(
            "Upload Demo Images",
            "POST",
            f"jobs/{self.job_id}/upload-demo",
            200
        )
        if success:
            print("   Demo images generated successfully")
        return success

    def test_start_synthesis(self):
        """Test starting DWI synthesis"""
        if not self.job_id:
            print("❌ No job ID available for synthesis test")
            return False
            
        success, response = self.run_test(
            "Start Synthesis",
            "POST",
            f"jobs/{self.job_id}/synthesize",
            200,
            data={
                "job_id": self.job_id,
                "b_values": [0, 400, 800, 1000, 1400]
            }
        )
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

def main():
    print("🧠 DWI Synthesis API Testing")
    print("=" * 50)
    
    tester = DWISynthesisAPITester()
    
    # Test sequence
    tests = [
        ("API Root", tester.test_api_root),
        ("Get Models", tester.test_get_models),
        ("Create Job", tester.test_create_job),
        ("Upload Demo Images", tester.test_upload_demo_images),
        ("Start Synthesis", tester.test_start_synthesis),
        ("Get Job Status (with completion wait)", tester.test_get_job_status),
        ("AI Explanation", tester.test_ai_explanation),
        ("List Jobs", tester.test_list_jobs),
    ]
    
    failed_tests = []
    
    for test_name, test_func in tests:
        try:
            if not test_func():
                failed_tests.append(test_name)
        except Exception as e:
            print(f"❌ {test_name} crashed: {str(e)}")
            failed_tests.append(test_name)
    
    # Print results
    print("\n" + "=" * 50)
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