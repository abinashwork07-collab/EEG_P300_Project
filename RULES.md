# EEG P300 Speller - Poore Rules (kab kya chalana hai)

Project folder: `C:\Users\ASUS\OneDrive\Desktop\EEG_P300_Project\EEG_P300_Project\`
Har command isi folder me, `(.venv)` active hone par chalao.

---------------------------------------------------------------------
## 0. SAFETY (har baar, har session se pehle)
1. Laptop **battery par** (charger nikala hua). Koi mains wala device laptop ke USB par nahi.
2. Electrodes ke saath **460k series resistors** lage hon: E1 -> +S, E2 -> -S, E3 -> GND. E4 unused.
3. Tingling / takleef ho to turant electrodes hata do.
4. Ye medical device nahi hai. Wiring kisi teacher / senior ko dikha do.
5. AD620 VOUT -> (47k) -> ADS1115 A0. VOUT kabhi negative ya 3.0 V se upar na jaye.
6. Arduino IDE (Serial Monitor) band rakho, warna COM7 "Access denied" aata hai.

---------------------------------------------------------------------
## 1. Electrode / posture rules
- E1 (+S): maathe ke beech, hairline ke paas. E2 (-S): kaan ke peeche haddi (mastoid). E3 (GND): doosre kaan ke peeche.
- Skin saaf karo (alcohol wipe), sukhne do, gel lagao, achhe se dabao.
- Leads twist karo aur tape se kapde par fix karo. Phone / tube light / extension board se door.
- Jaw dheela, maatha relaxed, haath godi me, seedhe baitho.
- Blink green cue ke 2 sec me; flashes ke time kam. Sirf target letter dekho aur uski flash gino.
- Setup ek session ke beech me mat chhedo, aur koshish karo ki sab sessions me electrodes ek jaise lagen.

---------------------------------------------------------------------
## 2. Roz ka flow (ek round)

### Step A - Signal check (25 sec, har session se pehle)
```
$env:P300_NO_PLOT=1; $env:P300_MAX_SECONDS=25; python hardware\esp32_connection.py
Remove-Item Env:P300_MAX_SECONDS
Remove-Item Env:P300_NO_PLOT
python ml\signal_check.py
```
Achha signal: **1-30 Hz <= ~100 uV**, hum <= ~100 uV, spikes kam, mean 0.5-2.5 V ke beech.
Kharab (hum 1000+ uV, raw rail-to-rail): calibration mat chalao. Electrodes / wires / contact theek karo.
(Agar `signal_check` pehle hi chal jaye aur error aaye to use alag se dobara chalao.)

### Step B - Calibration (~6.5 min, saare 26 letters)
```
python main.py
```
UI me: **"1) Calibration - ALL letters"**, `Seq per letter = 5`, **START**.
- Har letter 2 sec **green** (cue), phir flashes. Sirf us green letter ko dekho.
- Window band mat karo jab tak popup "Saare 26 letters ka calibration complete" na aaye.
- Popup ke baad UI band karo. Phir apne aap 2 graph khulte hain (ek ke baad ek, pehla band karo):
  - **Graph 1:** is session ka P300 vs NON-P300, **P300 peak point** (ms aur uV) marked.
  - **Graph 2:** saare achhe sessions ka **jama (cumulative)** graph + har session ka difference + peak point + p-value.
- Data save: `data\sessions\<session_id>\` (raw EEG + 26 event files + graph).

### Step C - Train
```
python ml\train_real.py
```
Ye saare achhe sessions (calibration + free-mode ka labelled data) jodke train karta hai, aur dikhata hai AUC, letter accuracy aur pichli trainings ki history. Model `models\p300_real.joblib` me save (purana `p300_real_prev.joblib`).

Options:
```
python ml\train_real.py --latest                 (sirf sabse naya session)
python ml\train_real.py --session ID1 ID2        (sirf ye sessions)
python ml\train_real.py --calib-only             (free-mode ka data train me na lo)
python ml\train_real.py --no-gate                (shor wale sessions bhi jodo)
```

### Step D - Free mode (live letter)
```
python main.py
```
UI me: **"2) Free Spell (model se)"**, `Free seq = 10 se 15` (zyada = zyada accurate, zyada time), 
**Target letter dropdown = jo letter tum soch rahe ho** (intended). **START**.
- Har round (~20-30 sec) ke baad predicted letter Output me judta hai aur cyan me dikhta hai.
- Status me dikhta hai: `Predicted 'X' | intended 'H' -> SAHI/galat | Score a/b`.
- Dusra letter chahiye to rounds ke beech (5 sec rest) dropdown badlo.
- STOP dabao, window band karo. Free-mode ka score terminal me aata hai aur graphs khulte hain.
- Free-mode ka data bhi labelled hai (intended letter se), isliye agli training me khud judega.
- Agar model WEAK ho to UI chetavni deta hai (abhi bhi chala sakte ho).
- Predictions: `data\sessions\<id>\free_predictions_<id>.csv`.
- Band karne ke baad **Free-mode graph** khulta hai: har picked letter ka alag peak point aur letter likha hua (upar sab rounds ek graph me, neeche har round alag).

### Step E - Retrain loop (model sudharne ka tareeka)
Loop: **Signal check -> Calibration -> Train -> Free mode (5-10 rounds) -> Train -> ...**
- Free me letters galat aayein -> aur calibration karo (Step B), phir Step C. Zyada achha data = behtar model.
- Har train ke baad "Pichli trainings" table dekho: AUC badh raha hai to sahi raasta hai.
- Naya model purane se kharab nikle to `models\p300_real_prev.joblib` ko `p300_real.joblib` naam se copy karke wapas la sakte ho.

---------------------------------------------------------------------
## 3. Results kaise padhein
| Cheez | Matlab |
|---|---|
| AUC ~0.50 | Model sirf shor dekh raha hai (P300 nahi mila) |
| AUC 0.56-0.65 | Thoda P300 mila. Free seq 12-15 rakho |
| AUC 0.65+ | Achha |
| Letter accuracy | Chance ~3%. 10%+ matlab asar hai |
| Graph peak point | 250-550 ms me target - non-target ka sabse bada difference (ms aur uV). Asli P300 ~ 5-10 uV, 300-500 ms |
| p-value (erp_all) | < 0.05 = difference sirf shor se aane ka chance kam. Har session me positive hona chahiye |
| Graph 70 uV jaisa bada difference | Shor/blink hai, P300 nahi |

Sirf ek session ka graph dhokha de sakta hai. **Jama graph (Graph 2) aur train ka cross-validation** hi asli saboot hain.

---------------------------------------------------------------------
## 4. Alag se chalane wale commands
```
python ml\signal_check.py                 # sabse naya recording ka shor / hum / spikes
python ml\erp_plot.py                      # sabse naye session ka P300 graph (peak marked)
python ml\erp_plot.py <session_id>         # kisi ek session ka
python ml\erp_all.py                       # saare achhe sessions ka jama graph (peak marked)
python ml\free_plot.py                     # sabse naye free-mode session ka graph (har picked letter ka peak)
python ml\free_plot.py <session_id>        # kisi ek free-mode session ka
python ml\erp_all.py --no-gate             # shor wale sessions bhi
python ml\erp_all.py --legacy              # purane data\ wale sessions bhi
python ui\p300_speller.py                  # sirf UI (EEG record nahi hota)
python hardware\esp32_connection.py        # sirf logger
```

---------------------------------------------------------------------
## 5. Kharab session kaise hatayein
- Jis session ka robust shor 80 uV se zyada ho wo **khud skip** hota hai (print me "SKIP/HATA DIYA").
- Limit badalni ho: `$env:P300_QUALITY_MAX_UV=120` (phir train/graph chalao).
- Kisi session ko hamesha ke liye hatana ho to `data\sessions\<id>` folder ko kisi aur jagah le jao.

---------------------------------------------------------------------
## 6. Problems aur fix
| Problem | Fix |
|---|---|
| `Access is denied` COM7 | Arduino IDE / dusra serial program band, USB nikaal ke lagao, `Get-Process python` se purana python band |
| Calibration 25 sec par ruk gaya | `Remove-Item Env:P300_MAX_SECONDS` (main.py ab khud hata deta hai) |
| Logger ka graph nahi aa raha | `Remove-Item Env:P300_NO_PLOT` |
| UI turant band | `ui\p300_speller.py` me galat code to nahi? pehli lines `"""` aur `EEG P300 Speller - Stimulus Presentation UI` honi chahiye |
| `No module named paths/real_data...` | Wo file `ml\` me nahi hai |
| "Trained model nahi hai" | Pehle calibration, phir `python ml\train_real.py` |
| Hum 1000+ uV / raw rail-to-rail | Charger nikalo, electrode contact / GND wire / resistor check, leads door rakho |
| "no labelled flashes" | Us session me calibration/free chala hi nahi |
| AUC ~0.5 baar-baar | Contact (gel, skin prep), relaxed body, aur sessions. Sirf 1 session par bharosa mat karo |

---------------------------------------------------------------------
## 7. Folder map
```
main.py                     poora system (logger + UI + baad me graphs)
ui\p300_speller.py          UI (calibration, free mode)
hardware\esp32_connection.py  EEG logger
ml\signal_check.py          signal quality check
ml\erp_plot.py              ek session ka P300 graph (peak marked)
ml\erp_all.py               jama graph (peak marked, p-value)
ml\free_plot.py             free mode ka graph (har picked letter + peak)
ml\real_data.py             processing + quality gate
ml\train_real.py            training + history
ml\live_predict.py          free mode prediction
data\sessions\<id>\         har session ka raw + events + graph
models\p300_real.joblib     trained model (+ train_history.csv)
```