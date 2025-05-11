@echo off
:: Batch script to run tests in virtual environment
echo Running tests in virtual environment...

:: Check if venv exists
if not exist venv (
    echo Virtual environment not found!
    echo Creating virtual environment...
    python -m venv venv
    echo Installing dependencies...
    call venv\Scripts\activate
    pip install -r requirements.txt
) else (
    echo Using existing virtual environment...
)

:: Activate venv and run tests
call venv\Scripts\activate
cd tests
python run_tests.py %*
cd ..

echo Tests completed. 