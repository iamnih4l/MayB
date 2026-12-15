# MayB Windows Installation & Setup Script
$ErrorActionPreference = "Stop"

Write-Host "Creating Python 3.12 virtual environment..."
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

Write-Host "Installing Dashboard dependencies and building frontend..."
Push-Location dashboard
npm install
npm run build
Pop-Location

Write-Host "Verifying dependencies..."
.\.venv\Scripts\python.exe scripts/verify_deps.py
