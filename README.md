# Brain Signal Reader using Embedded System and Machine Learning
EEG P300 speller: Ag/AgCl electrodes -> AD620 amplifier -> ADS1115 ADC -> ESP32 -> Python logger (~350 Hz)
-> P300 classifier (shrinkage LDA) -> Tkinter speller -> predicted letter.

Project report topic: low-cost EEG-based assistive-communication prototype (student project, **not a medical device**).

---

## 1. Folder map

| Path | What it is |
|---|---|
| `main.py` | Starts logger + speller together, then makes the graphs |
| `ui/p300_speller.py` | Tkinter speller (calibration + free mode) |
| `hardware/esp32_connection.py` | Reads the ESP32 over USB serial and saves raw CSV |
| `hardware/esp32_ads1115_sketch/esp32_ads1115_sketch.ino` | **Arduino sketch** for the ESP32 (ADS1115 on I2C) |
| `ml/` | Signal processing, training (`train_real.py`), live prediction, graphs |
| `RULES.md` | Step-by-step rules and commands (what to run when) |
| `data/` | Recordings (created automatically; **not** uploaded to GitHub) |
| `models/` | Trained model (`p300_real.joblib`) |

---

## 2. Setting up a NEW laptop (everything in one place)

### 2.1 Install these programs (one time)
| Program | Where | Note |
|---|---|---|
| Python 3.12 or newer | python.org | Tick **Add python.exe to PATH**. In the installer keep **tcl/tk and IDLE** ticked (needed for the speller window). |
| Git | git-scm.com (or `winget install --id Git.Git -e`) | for `git clone` / `git push` |
| VS Code | code.visualstudio.com | + the *Python* extension |
| Arduino IDE 2.x | arduino.cc | only needed to upload the ESP32 sketch |
| USB driver | Silicon Labs **CP210x** (most ESP32 boards) or **CH340** | if the ESP32 does not show up as a COM port |

Check in PowerShell:
```powershell
python --version      # expected: Python 3.12.x or newer
git --version         # expected: git version 2.x
```

### 2.2 Get the code
```powershell
cd $HOME\Desktop
git clone https://github.com/<YOUR_USERNAME>/<REPO_NAME>.git
cd <REPO_NAME>
```
Expected: a folder containing `main.py`, `ui`, `ml`, `hardware`.

### 2.3 Python environment + all libraries (one command set)
Allow scripts once (only if activation is blocked):
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```
Then:
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```
(or the same in one go: `powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1`)

Same libraries written out one by one (if you do not want the file):
```powershell
pip install pyserial numpy scipy pandas scikit-learn joblib matplotlib
pip install pylsl        # optional (LSL markers)
```
Check:
```powershell
python -c "import serial, numpy, scipy, pandas, sklearn, joblib, matplotlib, tkinter; print('All imports OK')"
```
Expected: `All imports OK`. The prompt shows `(.venv)` while the environment is active
(activate again in every new terminal: `.\.venv\Scripts\Activate.ps1`).

| Library | Used for |
|---|---|
| pyserial | reading the ESP32 serial port |
| numpy, scipy | filtering (Butterworth), resampling, maths |
| pandas | CSV session files |
| scikit-learn, joblib | LDA classifier, saving the model |
| matplotlib | live graph and all result graphs |
| tkinter | speller window (comes with Python, not installed with pip) |
| pylsl (optional) | LSL markers |

### 2.4 Arduino IDE: ESP32 board + libraries (one time)
1. **File > Preferences > Additional boards manager URLs**, add:
   `https://espressif.github.io/arduino-esp32/package_esp32_index.json`
2. **Tools > Board > Boards Manager** -> search **esp32** -> install *esp32 by Espressif Systems*.
3. **Tools > Manage Libraries** -> install:
   - **Adafruit ADS1X15**
   - **Adafruit BusIO** (installed together when asked "Install all")
   - `Wire` is built in (nothing to install).
4. Open `hardware/esp32_ads1115_sketch/esp32_ads1115_sketch.ino`
   (the folder name and the `.ino` name must be the same).
5. **Tools > Board > ESP32 Arduino > ESP32 Dev Module**, **Tools > Port** = your ESP32 COM port, click **Upload**.
6. Serial Monitor at **115200 baud** shows `ADS1115 READY` and ADC lines.
   **Close Serial Monitor / Arduino IDE before running Python** (otherwise "COM port access denied").

Wiring used by the sketch: ADS1115 **SDA -> GPIO21, SCL -> GPIO22**, VDD 3.3 V, all grounds common,
AD620 output -> (series resistor) -> ADS1115 **A0**.

### 2.5 Find the COM port
```powershell
python -m serial.tools.list_ports
```
Expected: a line like `COM7 - Silicon Labs CP210x USB to UART Bridge`.
The logger auto-detects CP210x boards. For another board (CH340) or to force a port:
```powershell
$env:ESP32_PORT="COM7"
```

### 2.6 First test (no electrodes on the body)
```powershell
$env:P300_NO_PLOT=1; $env:P300_MAX_SECONDS=25; python hardware\esp32_connection.py
Remove-Item Env:P300_MAX_SECONDS
Remove-Item Env:P300_NO_PLOT
python ml\signal_check.py
```
Expected: `Recorded ... samples in 25.0 s -> average sample rate ~350 Hz`. With A0 tied to GND the mean is ~0 V and the line is flat.

---

## 3. Run commands (daily use)
```powershell
cd <project folder>
.\.venv\Scripts\Activate.ps1

python ml\signal_check.py        # quick signal check of the newest recording
python main.py                   # logger + speller (calibration / free mode) + graphs
python ml\train_real.py          # train on all good sessions
python ml\erp_all.py             # cumulative P300 graph
python ml\free_plot.py           # free-mode graph with picked letters
```
More options and the full order of steps (check -> calibrate -> train -> free mode): see **RULES.md**.

## 4. Safety (always)
- Run the laptop **on battery** (charger unplugged) whenever electrodes are on the body; no mains-powered device on the laptop USB.
- Series protection resistors (about 460 k) in every electrode lead; stop immediately if there is any tingling or discomfort.
- Do not connect the AD620 output to the ADS1115 if it is negative or above ~3 V (ADS1115 runs at 3.3 V).
- Student prototype, not a medical device - show the wiring to a teacher/senior before use.

## 5. Troubleshooting
| Problem | Fix |
|---|---|
| `Access is denied` on COM port | Close Arduino IDE / Serial Monitor; replug USB; `Get-Process python` and stop old Python |
| ESP32 not in `list_ports` | Install CP210x / CH340 driver; try another USB cable (data cable, not charge-only) |
| `ModuleNotFoundError` | Activate `.venv` and run `pip install -r requirements.txt` |
| `No module named tkinter` | Re-run the Python installer -> Modify -> tick *tcl/tk and IDLE* |
| `ADS1115 NOT FOUND` | Check SDA/SCL (GPIO21/22), 3.3 V, GND, ADDR pin to GND |
| Calibration stops after 25 s | `Remove-Item Env:P300_MAX_SECONDS` |
| Raw signal swings 0 - 3.7 V, huge 50 Hz hum | Floating input or ground not common: join all GND, check electrode contact |

## 6. Updating GitHub later
```powershell
git add .
git commit -m "describe what changed"
git push
```