# Running the tests

Run the commands from the repository root. The suite uses Qt's offscreen
platform and simulated inputs. No physical camera, display or GPU is required.
Keep the checked-in model files in place because startup tests verify their paths.

## Linux setup

Use Python 3.11. On a minimal Ubuntu 24.04 installation, install the shared
libraries used by Qt and OpenCV first.

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends libgl1 libglib2.0-0t64 libegl1 libxkbcommon0
```

Create a virtual environment and install the CPU versions used in CI.
The development requirements include the application dependencies.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
python -m pip install -r requirements-dev.txt
python -m pip check
```

## Run the suite

```bash
export QT_QPA_PLATFORM=offscreen
python -m pytest -q --cov=core --cov-report=term-missing
```

The [CI workflow](../.github/workflows/ci.yml) runs this command for pushes
and pull requests to `main`. The coverage report lists untested lines in
`core/`. It does not measure model accuracy.

To run just the configuration tests or generate a local HTML report, use
the following commands in the same environment.

```bash
python -m pytest -q tests/test_config.py
python -m pytest -q --cov=core --cov-report=html
```

Open `htmlcov/index.html` to browse the report.
