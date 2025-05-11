# Unit Tests for Aerial Object Detection System

This directory contains unit tests for the core modules of the aerial object detection system.

## Test Structure

- `conftest.py` - Shared fixtures for all tests
- `test_utils.py` - Utility functions for testing
- `test_*.py` - Individual test modules for each core component
- `run_tests.py` - Script to run all tests
- `pytest.ini` - Configuration for pytest
- `resources/` - Directory for test resources

## Running Tests

### Virtual Environment Setup

**IMPORTANT:** Always use a virtual environment to run tests. This ensures proper isolation and dependency management.

If you haven't created a virtual environment yet:
```bash
# Navigate to the project root directory
python -m venv venv

# Activate the virtual environment
# On Windows:
venv\Scripts\activate
# On Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Running All Tests

To run all tests, navigate to the tests directory and run:

```bash
# Make sure your virtual environment is activated
python run_tests.py
```

### Running with Code Coverage

To run tests with code coverage reporting:

```bash
# Make sure your virtual environment is activated
python run_tests.py --coverage
```

This will generate a coverage report in the `coverage_report` directory. Open `coverage_report/index.html` in a browser to view the detailed report.

### Running Specific Tests

To run a specific test module:

```bash
# Make sure your virtual environment is activated
pytest test_config.py -v
```

To run a specific test class or method:

```bash
# Make sure your virtual environment is activated
pytest test_config.py::TestConfig -v
pytest test_config.py::TestConfig::test_init_default -v
```

## Writing New Tests

When adding new features, please ensure to add corresponding tests:

1. Create a new test file following the naming convention `test_*.py`
2. Use the existing test modules as templates
3. Follow the same structure using pytest fixtures and test classes
4. Run the tests to ensure they pass

## Test Dependencies

The tests require the following packages:

- pytest
- pytest-cov
- pytest-mock

These are included in the project's requirements.txt file. 