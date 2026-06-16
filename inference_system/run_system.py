"""
System Runner
Convenience script to run the complete inference system.
"""

import subprocess
import sys
import time
import threading
import webbrowser
from pathlib import Path
import os

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent))

from config import API_HOST, API_PORT, STREAMLIT_PORT


def run_api():
    """Run the FastAPI server."""
    print("Starting FastAPI server...")
    subprocess.run([
        sys.executable, "-m", "uvicorn",
        "api:app",
        "--host", API_HOST,
        "--port", str(API_PORT),
        "--reload"
    ], cwd=Path(__file__).parent)


def run_dashboard():
    """Run the Streamlit dashboard."""
    print("Starting Streamlit dashboard...")
    env = os.environ.copy()
    env["API_BASE_URL"] = f"http://{API_HOST}:{API_PORT}"
    subprocess.run([
        sys.executable, "-m", "streamlit",
        "run", "dashboard.py",
        "--server.port", str(STREAMLIT_PORT),
        "--server.address", "localhost"
    ], cwd=Path(__file__).parent, env=env)


def run_both():
    """Run both API and dashboard."""
    # Start API in a separate thread
    api_thread = threading.Thread(target=run_api, daemon=True)
    api_thread.start()
    
    # Wait for API to start
    print("Waiting for API to start...")
    time.sleep(5)
    
    # Open browser
    print(f"Opening dashboard at http://localhost:{STREAMLIT_PORT}")
    webbrowser.open(f"http://localhost:{STREAMLIT_PORT}")
    
    # Run dashboard (blocking)
    run_dashboard()


def main():
    """Main entry point."""
    print("=" * 60)
    print("Cyberbullying Detection System")
    print("=" * 60)
    print("\nOptions:")
    print("1. Run API only")
    print("2. Run Dashboard only")
    print("3. Run both (recommended)")
    print("4. Test privacy cleaner")
    print("5. Test model loader")
    print("\n")
    
    choice = input("Enter choice (1-5): ").strip()
    
    if choice == "1":
        run_api()
    elif choice == "2":
        run_dashboard()
    elif choice == "3":
        run_both()
    elif choice == "4":
        # Test privacy cleaner
        from privacy_cleaner import PrivacyCleaner
        
        cleaner = PrivacyCleaner()
        test_text = """
        From: John Smith <john.smith@email.com>
        To: Jane Doe <jane@company.org>
        Date: January 15, 2024
        
        Hi Jane,
        
        This is a test message. Call me at 555-123-4567.
        
        Best,
        John
        """
        
        cleaned, counts = cleaner.clean(test_text)
        print("\nOriginal:")
        print(test_text)
        print("\nCleaned:")
        print(cleaned)
        print("\nRemovals:")
        for k, v in counts.items():
            print(f"  {k}: {v}")
    
    elif choice == "5":
        # Test model loader
        print("\nLoading models (this may take a while)...")
        from model_loader import get_model_loader
        
        loader = get_model_loader()
        print("\nLoaded models:")
        for key, status in loader.get_model_status().items():
            print(f"  {key}: {status['status']}")
        
        test_text = "This is a test message."
        print(f"\nTesting prediction with: '{test_text}'")
        
        result = loader.predict(test_text)
        if result:
            print(f"Prediction: {result.label}")
            print(f"Confidence: {result.confidence:.2%}")
    
    else:
        print("Invalid choice")


if __name__ == "__main__":
    main()
