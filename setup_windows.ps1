# ==========================================================
# Brain Signal Reader (EEG P300 Speller) - Windows setup
# Run from inside the project folder (where main.py is):
#   powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1
# ==========================================================
Set-Location $PSScriptRoot

Write-Host "`nPython version:" -ForegroundColor Cyan
python --version

Write-Host "`nCreating virtual environment (.venv)..." -ForegroundColor Yellow
python -m venv .venv
& "$PSScriptRoot\.venv\Scripts\Activate.ps1"

python -m pip install --upgrade pip
pip install -r requirements.txt

Write-Host "`nChecking imports..." -ForegroundColor Green
python -c "import serial, numpy, scipy, pandas, sklearn, joblib, matplotlib, tkinter; print('All imports OK')"

Write-Host "`nConnected serial ports (ESP32 should appear here):" -ForegroundColor Green
python -m serial.tools.list_ports

Write-Host "`nSETUP DONE. Next: connect ESP32, then  python hardware\esp32_connection.py  (see README.md)" -ForegroundColor Green