#!/usr/bin/env python
"""
Test runner script to run all unit tests for the object detection system.
"""

import os
import sys
import pytest
from pathlib import Path
import site

# Add parent directory to path so we can import modules
sys.path.insert(0, str(Path(__file__).parent.parent))

def is_in_virtualenv():
    """Check if running in a virtual environment"""
    return (
        hasattr(sys, 'real_prefix') or 
        (hasattr(sys, 'base_prefix') and sys.base_prefix != sys.prefix)
    )

def main():
    """Run all tests"""
    # Check if running in virtual environment
    if not is_in_virtualenv():
        print("WARNING: Not running in a virtual environment!")
        print("It's recommended to activate the project's virtual environment first:")
        print("    Windows: .\\venv\\Scripts\\activate")
        print("    Linux/Mac: source venv/bin/activate")
        choice = input("Continue anyway? (y/n): ")
        if choice.lower() != 'y':
            return 1
            
    # Change to the test directory
    test_dir = Path(__file__).parent
    os.chdir(test_dir)
    
    # Get test files
    test_files = list(test_dir.glob("test_*.py"))
    
    if not test_files:
        print("No test files found!")
        return 1
    
    print(f"Running {len(test_files)} test files...")
    
    # Run tests with pytest
    args = [
        "-v",               # Verbose output
        "--tb=short",       # Short traceback format
        "--color=yes",      # Colored output
        "--durations=5",    # Show slowest 5 tests
    ]
    
    # Add coverage if requested
    if "--coverage" in sys.argv:
        args.extend([
            "--cov=core",   # Measure coverage for core modules
            "--cov-report=term",  # Terminal report
            "--cov-report=html:coverage_report"  # HTML report
        ])
        
    result = pytest.main(args)
    
    # Print instruction for coverage report if generated
    if "--coverage" in sys.argv and result == 0:
        print("\nCoverage report generated in 'coverage_report' directory")
        print("Open 'coverage_report/index.html' in a browser to view the report")
    
    return result

if __name__ == "__main__":
    sys.exit(main()) 