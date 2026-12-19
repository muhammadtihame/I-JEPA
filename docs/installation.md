# Installation Guide

## Requirements
- Python 3.10, 3.11, or 3.12 (3.12 recommended on Apple Silicon)
- PyTorch >= 2.1, Torchvision >= 0.16

## macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

## Development & Optional Extras
```bash
pip install -e ".[dev,eval,dashboard,notebooks]"
```

## Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev,eval]"
```
