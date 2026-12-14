"""
EEG P300 Speller - Stimulus Presentation UI (v3)
=================================================
Row/Column (RC) paradigm with precise event timestamping.

Session ID: uses P300_SESSION_ID (set by main.py) as a shared base so
this run's event logs can be matched against the hardware's EEG log
from the same launch. Each calibration trial (each time START is
pressed) still gets its OWN file, with a trial-number suffix appended
to the shared base - otherwise pressing START a second time would
overwrite the first trial's CSV.
"""

import tkinter as tk
from tkinter import ttk, messagebox
import random
import time
import csv
import os
import sys
from datetime import datetime

try:
    from pylsl import StreamInfo, StreamOutlet
    LSL_AVAILABLE = True
except ImportError:
    LSL_AVAILABLE = False


# ================================================================
# CONFIGURATION
# ================================================================

ROWS = 5
COLS = 6
CHARACTERS = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

# Letters ke beech doori: CELL = ek letter ki jagah, BOX = dikhne wala dabba.
# Gap = CELL - BOX. Zyada doori chahiye to BOX chhota ya CELL bada karo.
CELL_W, CELL_H = 150, 70
BOX_W, BOX_H = 64, 44

NONE_LABEL = "(none)"             # Target letter dropdown: koi letter nahi (free mode me sirf prediction)

FLASH_DURATION_MS = 100
ISI_MS = 75
NUM_SEQUENCES = 10

FREE_ROUND_REST_MS = 5000       # free mode: result dikhane ke baad rest (is me Target letter dropdown badal sakte ho)
FREE_TAIL_WAIT_MS = 1200        # aakhri flash ke baad 0.8 s epoch + logger delay ka wait
CUE_MS = 2000                   # calibration: "is letter ko dekho" cue
CUE_COLOR = "#00B050"
RESULT_COLOR = "#00BFFF"
CALIB_REST_MS = 1500            # letters ke beech rest
SEQ_PER_LETTER_DEFAULT = 5      # "ALL letters" calibration: har letter ke liye sequences
FREE_SEQ_DEFAULT = 10           # free mode: ek letter ke liye sequences

# main.py session folder deta hai (data/sessions/<id>); standalone chalao to data/
LOG_DIR = os.environ.get("P300_SESSION_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(LOG_DIR, exist_ok=True)

ML_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ml")

# Shared session base from main.py, or generate our own if run standalone
BASE_SESSION_ID = os.environ.get(
    "P300_SESSION_ID",
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

FLASH_COLOR = "#FFFFFF"
IDLE_BG = "#1a1a1a"
IDLE_FG = "#CFCFCF"


class P300Speller:
    def __init__(self, root):
        self.root = root
        self.root.title("EEG P300 Speller")
        self.root.geometry("1100x700")
        self.root.configure(bg="black")

        print(f"Session ID: {BASE_SESSION_ID}")

        self.mode = tk.StringVar(value="calib_all")   # calib_all | calibration | free
        self.target_char = tk.StringVar(value=NONE_LABEL)
        self.running = False
        self.selected_text = ""

        self.flash_plan = []
        self.flash_pos = 0
        self.sequences_done = 0
        self.log_rows = []
        self.trial_counter = 0          # increments each time START is pressed
        self.trials_planned = 1         # how many trials one START press runs
        self.auto_remaining = 0         # trials still to auto-run after the current one
        self.auto_wait = False          # True while resting between auto trials
        self.trial_id = None            # set fresh at each start_run()
        self.cur_mode = "calibration"   # is trial ka asli mode: calibration | free
        self.cur_target = ""            # is trial ka target letter (calibration)
        self.cur_nseq = NUM_SEQUENCES   # is trial me kitni sequences
        self.letter_queue = []          # ALL-letters calibration: baaki letters
        self.run_token = 0
        self.free_active = False
        self.free_bundle = None
        self.free_events = []
        self.free_round = 0
        self.free_hits = 0              # free mode: kitni baar predicted == intended
        self.free_total = 0
        self.raw_path = os.path.join(LOG_DIR, f"eeg_raw_session_{BASE_SESSION_ID}.csv")
        self.current_onset = None

        self.lsl_outlet = None
        if LSL_AVAILABLE:
            try:
                info = StreamInfo("P300_Markers", "Markers", 1, 0, "string", "p300speller001")
                self.lsl_outlet = StreamOutlet(info)
            except Exception:
                self.lsl_outlet = None

        self._build_grid_data()
        self._build_ui()

    def _build_grid_data(self):
        pad = ROWS * COLS - len(CHARACTERS)
        chars = CHARACTERS + ["_"] * pad
        self.grid_chars = [chars[r * COLS:(r + 1) * COLS] for r in range(ROWS)]

    def _build_ui(self):
        title = tk.Label(self.root, text="EEG P300 SPELLER", font=("Arial", 26, "bold"),
                          bg="black", fg="white")
        title.pack(pady=10)

        self.status_label = tk.Label(self.root, text="Status: Ready", font=("Arial", 13),
                                      bg="black", fg="#AAAAAA")
        self.status_label.pack()
        self.seq_label = tk.Label(self.root, text="Sequence: 0 / 0", font=("Arial", 13, "bold"),
                                   bg="black", fg="#00FF88")
        self.seq_label.pack()

        text_frame = tk.Frame(self.root, bg="black")
        text_frame.pack(pady=8)
        tk.Label(text_frame, text="Output:", font=("Arial", 14, "bold"),
                 bg="black", fg="white").pack(side="left", padx=6)
        self.text_label = tk.Label(text_frame, text="", font=("Arial", 18),
                                    width=30, relief="sunken", anchor="w",
                                    bg="#111111", fg="#00FF88")
        self.text_label.pack(side="left")

        cell_w, cell_h = CELL_W, CELL_H
        canvas_w = COLS * cell_w
        canvas_h = ROWS * cell_h
        self.canvas = tk.Canvas(self.root, width=canvas_w, height=canvas_h,
                                 bg=IDLE_BG, highlightthickness=0)
        self.canvas.pack(pady=8)

        self.cell_rects = [[None] * COLS for _ in range(ROWS)]
        self.cell_texts = [[None] * COLS for _ in range(ROWS)]
        for r in range(ROWS):
            for c in range(COLS):
                # box cell ke beech me, dono taraf khaali jagah -> letters door door
                x0 = c * cell_w + (cell_w - BOX_W) / 2
                y0 = r * cell_h + (cell_h - BOX_H) / 2
                x1, y1 = x0 + BOX_W, y0 + BOX_H
                rect = self.canvas.create_rectangle(x0, y0, x1, y1,
                                                      fill=IDLE_BG, outline="#333333", width=2)
                txt = self.canvas.create_text((x0 + x1) / 2, (y0 + y1) / 2,
                                               text=self.grid_chars[r][c],
                                               font=("Arial", 24, "bold"), fill=IDLE_FG)
                self.cell_rects[r][c] = rect
                self.cell_texts[r][c] = txt

        self.canvas.bind("<Button-1>", self._on_canvas_click)

        ctrl = tk.Frame(self.root, bg="black")
        ctrl.pack(pady=10)

        tk.Radiobutton(ctrl, text="1) Calibration - ALL letters", variable=self.mode,
                        value="calib_all", bg="black", fg="white",
                        selectcolor="#333333", font=("Arial", 11)).grid(row=0, column=0, padx=8)
        tk.Radiobutton(ctrl, text="2) Free Spell (model se)", variable=self.mode,
                        value="free", bg="black", fg="white",
                        selectcolor="#333333", font=("Arial", 11)).grid(row=0, column=1, padx=8)
        tk.Radiobutton(ctrl, text="Calibration (ek letter)", variable=self.mode,
                        value="calibration", bg="black", fg="white",
                        selectcolor="#333333", font=("Arial", 11)).grid(row=0, column=2, padx=8)

        ctrl2 = tk.Frame(self.root, bg="black")
        ctrl2.pack(pady=(0, 4))
        tk.Label(ctrl2, text="Seq per letter:", bg="black", fg="white",
                 font=("Arial", 11)).grid(row=0, column=0, padx=(0, 4))
        self.seq_letter_var = tk.IntVar(value=SEQ_PER_LETTER_DEFAULT)
        tk.Spinbox(ctrl2, from_=1, to=20, width=4, textvariable=self.seq_letter_var,
                   font=("Arial", 11)).grid(row=0, column=1)
        tk.Label(ctrl2, text="Free seq:", bg="black", fg="white",
                 font=("Arial", 11)).grid(row=0, column=2, padx=(16, 4))
        self.seq_free_var = tk.IntVar(value=FREE_SEQ_DEFAULT)
        tk.Spinbox(ctrl2, from_=1, to=30, width=4, textvariable=self.seq_free_var,
                   font=("Arial", 11)).grid(row=0, column=3)

        tk.Label(ctrl2, text="Target letter:", bg="black", fg="white",
                 font=("Arial", 11)).grid(row=0, column=4, padx=(16, 4))
        target_menu = ttk.Combobox(ctrl2, textvariable=self.target_char,
                                    values=[NONE_LABEL] + CHARACTERS, width=6, state="readonly")
        target_menu.grid(row=0, column=5)

        tk.Label(ctrl2, text="Trials:", bg="black", fg="white",
                 font=("Arial", 11)).grid(row=0, column=6, padx=(16, 4))
        self.trials_var = tk.IntVar(value=1)
        tk.Spinbox(ctrl2, from_=1, to=30, width=4, textvariable=self.trials_var,
                   font=("Arial", 11)).grid(row=0, column=7)

        btns = tk.Frame(self.root, bg="black")
        btns.pack(pady=10)
        self.start_btn = tk.Button(btns, text="START", font=("Arial", 14, "bold"),
                                    width=10, command=self._on_start_button)
        self.start_btn.grid(row=0, column=0, padx=8)
        self.stop_btn = tk.Button(btns, text="STOP", font=("Arial", 14, "bold"),
                                   width=10, command=self.stop_run)
        self.stop_btn.grid(row=0, column=1, padx=8)
        tk.Button(btns, text="CLEAR TEXT", font=("Arial", 14, "bold"), width=10,
                  command=self.clear_text).grid(row=0, column=2, padx=8)

        self.info_label = tk.Label(self.root, text=self._lsl_status_text(),
                                    font=("Arial", 10), bg="black", fg="#777777")
        self.info_label.pack(pady=(6, 0))

    def _lsl_status_text(self):
        return ("LSL marker stream: ACTIVE (P300_Markers)" if self.lsl_outlet
                else "LSL not available - install 'pylsl' to stream markers to your EEG recorder")

    def _on_canvas_click(self, event):
        if self.running:
            return
        col = event.x // (self.canvas.winfo_width() // COLS)
        row = event.y // (self.canvas.winfo_height() // ROWS)
        if 0 <= row < ROWS and 0 <= col < COLS:
            ch = self.grid_chars[row][col]
            if ch != "_":
                self.selected_text += ch
                self.text_label.config(text=self.selected_text)

    def clear_text(self):
        self.selected_text = ""
        self.text_label.config(text="")

    def _int_var(self, var, default):
        try:
            return max(1, int(var.get()))
        except (ValueError, tk.TclError):
            return default

    def _on_start_button(self):
        if self.running or self.auto_wait or self.free_active:
            return
        self.auto_wait = False
        mode = self.mode.get()
        self.letter_queue = []
        if mode == "calib_all":
            letters = list(CHARACTERS)
            random.shuffle(letters)          # random order - pattern yaad na ho
            self.letter_queue = letters
            self.trials_planned = len(letters)
            self.auto_remaining = len(letters) - 1
        elif mode == "free":
            if not self._load_free_model():
                return
            self.free_active = True
            self.free_round = 0
            self.free_hits = 0
            self.free_total = 0
            self.trials_planned = 0
            self.auto_remaining = 0
        else:
            if self.target_char.get() not in CHARACTERS:
                messagebox.showinfo("Target letter", "Is mode me pehle 'Target letter' dropdown se ek letter chuno.")
                return
            n = self._int_var(self.trials_var, 1)
            self.trials_planned = n
            self.auto_remaining = n - 1
        self.start_run()

    def _load_free_model(self):
        if ML_DIR not in sys.path:
            sys.path.insert(0, ML_DIR)
        try:
            import live_predict
        except Exception as e:                                   # noqa: BLE001
            messagebox.showinfo("Free mode", f"live_predict load nahi hua:\n{e}")
            return False
        self._live = live_predict
        self.free_bundle = live_predict.load_bundle()
        if self.free_bundle is None:
            messagebox.showinfo("Free mode",
                                "Abhi trained model nahi hai.\n\n"
                                "Pehle 'Calibration - ALL letters' chalao, phir terminal me:\n"
                                "    python ml\\train_real.py\nphir free mode.")
            return False
        if not os.path.exists(self.raw_path):
            messagebox.showinfo("Free mode",
                                "EEG raw file nahi mili. Free mode ko 'python main.py' se chalao "
                                "(logger saath me chalta hai).")
            return False
        auc = self.free_bundle.get("cv_auc", 0.0)
        verdict = self.free_bundle.get("verdict", "?")
        self.info_label.config(text=f"Model: AUC {auc:.2f} ({verdict}), "
                                    f"{self.free_bundle.get('n_epochs', 0)} epochs")
        if verdict == "WEAK":
            ask = getattr(messagebox, "askyesno", None)
            if ask and not ask("Model weak hai",
                               f"Abhi ka model weak hai (AUC {auc:.2f}), letters shayad galat aayenge.\n"
                               "Aur calibration + train se model behtar hoga.\n\n"
                               "Phir bhi free mode chalana hai?"):
                return False
        return True

    def _auto_next(self):
        if not self.auto_wait:        # STOP was pressed during the rest
            return
        self.auto_wait = False
        self.start_run()

    def start_run(self):
        if self.running:
            return
        self.running = True
        self.sequences_done = 0
        self.log_rows = []
        self.run_token += 1
        token = self.run_token

        mode = self.mode.get()
        if mode == "free":
            # "Target letter" dropdown = jo letter tum soch rahe ho (intended). Isse accuracy
            # naapi jaati hai aur ye data model ko sudharne (retrain) ke kaam aata hai.
            tc = self.target_char.get()
            self.cur_mode, self.cur_target = "free", (tc if tc in CHARACTERS else "")
            self.cur_nseq = self._int_var(self.seq_free_var, FREE_SEQ_DEFAULT)
        elif mode == "calib_all":
            self.cur_mode = "calibration"
            self.cur_target = self.letter_queue.pop(0) if self.letter_queue else CHARACTERS[0]
            self.cur_nseq = self._int_var(self.seq_letter_var, SEQ_PER_LETTER_DEFAULT)
        else:
            self.cur_mode = "calibration"
            self.cur_target = self.target_char.get() if self.target_char.get() in CHARACTERS else CHARACTERS[0]
            self.cur_nseq = NUM_SEQUENCES

        # New trial ID each time START is pressed, so trials never overwrite
        self.trial_counter += 1
        self.trial_id = f"{BASE_SESSION_ID}_t{self.trial_counter:02d}"

        self.start_btn.config(state="disabled")
        self.seq_label.config(text=self._seq_text())
        if self.cur_mode == "calibration":
            self._show_cue(self.cur_target)
            self.status_label.config(
                text=f"Status: Letter {self.trial_counter} of {self.trials_planned} - "
                     f"SIRF '{self.cur_target}' ko dekho (green)")
            self.root.after(CUE_MS, self._begin_flashes, token)
        else:
            if self.cur_target:
                self.status_label.config(
                    text=f"Status: Free Spell - SIRF '{self.cur_target}' ko dekho (Target letter dropdown)")
            else:
                self.status_label.config(text="Status: Free Spell - jo letter likhna hai usi ko dekho")
            self._begin_flashes(token)

    def _seq_text(self):
        if self.cur_mode == "free":
            return f"Round {self.free_round + 1}   |   Sequence: {self.sequences_done} / {self.cur_nseq}"
        return (f"Trial {self.trial_counter} of {self.trials_planned}   |   "
                f"Sequence: {self.sequences_done} / {self.cur_nseq}")

    def _cell_of(self, ch):
        for r in range(ROWS):
            for c in range(COLS):
                if self.grid_chars[r][c] == ch:
                    return r, c
        return None

    def _show_cue(self, ch, color=CUE_COLOR):
        pos = self._cell_of(ch)
        if pos:
            r, c = pos
            self.canvas.itemconfig(self.cell_rects[r][c], fill=color)
            self.canvas.itemconfig(self.cell_texts[r][c], fill="#000000")

    def _begin_flashes(self, token):
        if not self.running or token != self.run_token:
            return
        self._reset_grid_visual()
        self._build_new_sequence()
        self.flash_pos = 0
        self.root.after(ISI_MS, self._run_next_flash)

    def stop_run(self):
        self.auto_remaining = 0
        self.letter_queue = []
        self.free_active = False
        self.run_token += 1
        if self.auto_wait:
            self.auto_wait = False
            self.status_label.config(text="Status: Stopped")
            self.start_btn.config(state="normal")
        if not self.running:
            return
        self.running = False
        self._reset_grid_visual()
        self.status_label.config(text="Status: Stopped")
        self.start_btn.config(state="normal")
        self._save_log()

    def _build_new_sequence(self):
        events = [("row", r) for r in range(ROWS)] + [("col", c) for c in range(COLS)]
        random.shuffle(events)
        self.flash_plan = events

    def _run_next_flash(self):
        if not self.running:
            return

        if self.flash_pos >= len(self.flash_plan):
            self.sequences_done += 1
            self.seq_label.config(text=self._seq_text())

            if self.sequences_done >= self.cur_nseq:
                self.running = False
                self._reset_grid_visual()
                self._save_log()
                if self.cur_mode == "free":
                    self.status_label.config(text="Status: Soch raha hoon (EEG padh ke letter nikal raha hoon)...")
                    self.free_events = list(self.log_rows)
                    self.root.after(FREE_TAIL_WAIT_MS, self._free_predict, self.run_token)
                    return
                if self.auto_remaining > 0:
                    self.auto_remaining -= 1
                    self.auto_wait = True
                    self.status_label.config(
                        text=f"Status: '{self.cur_target}' done - rest, agla letter aa raha hai")
                    self.root.after(CALIB_REST_MS if self.mode.get() == "calib_all" else 4000,
                                    self._auto_next)
                    return
                self.status_label.config(text="Status: Calibration done")
                self.start_btn.config(state="normal")
                if self.mode.get() == "calib_all":
                    messagebox.showinfo(
                        "Done", f"Saare {self.trial_counter} letters ka calibration complete.\n\n"
                                f"Data is folder me saved hai:\n{os.path.abspath(LOG_DIR)}\n\n"
                                "Ab UI band karo (graph khulega), phir terminal me:\n"
                                "    python ml\\train_real.py")
                else:
                    messagebox.showinfo("Done", f"Calibration complete for target "
                                                 f"'{self.cur_target}'.\n"
                                                 f"{self.trial_counter} trial(s) saved.")
                return

            self._build_new_sequence()
            self.flash_pos = 0
            self.root.after(ISI_MS, self._run_next_flash)
            return

        event_type, idx = self.flash_plan[self.flash_pos]
        self._highlight(event_type, idx, True)

        onset = time.perf_counter()
        onset_wall = datetime.now().isoformat()
        self.current_onset = onset

        is_target = None
        chars_in_event = self._chars_for(event_type, idx)
        if self.cur_target:
            is_target = int(self.cur_target in chars_in_event)

        self._send_marker(event_type, idx, is_target)

        self._pending_event = {
            "session_id": BASE_SESSION_ID,
            "trial_id": self.trial_id,
            "mode": self.cur_mode,
            "target": self.cur_target,
            "sequence_num": self.sequences_done + 1,
            "flash_index": self.flash_pos,
            "event_type": event_type,
            "index": idx,
            "chars": "".join(chars_in_event),
            "is_target": is_target if is_target is not None else "",
            "onset_wall_time": onset_wall,
            "onset_perf_counter": onset,
        }

        self.root.after(FLASH_DURATION_MS, self._end_flash, event_type, idx)

    def _end_flash(self, event_type, idx):
        self._highlight(event_type, idx, False)
        offset = time.perf_counter()
        self._pending_event["offset_perf_counter"] = offset
        self.log_rows.append(self._pending_event)

        self.flash_pos += 1
        self.root.after(ISI_MS, self._run_next_flash)

    def _free_predict(self, token):
        """Round khatam: raw EEG padh ke letter nikalo, dikhao, phir agla round."""
        if not self.free_active or token != self.run_token:
            return
        res = None
        try:
            res = self._live.predict_round(self.raw_path, self.free_events_round(), self.free_bundle)
        except Exception as e:                                   # noqa: BLE001
            self.status_label.config(text=f"Status: Prediction error: {e}")
        if res is None:
            self.status_label.config(text="Status: Is round me EEG data kam/kharab tha - dobara")
        else:
            ch = res["letter"]
            intended = self.cur_target
            ok = bool(intended) and (ch == intended)
            if intended:
                self.free_total += 1
                self.free_hits += int(ok)
            self.selected_text += " " if ch == "_" else ch
            self.text_label.config(text=self.selected_text)
            self._show_cue(ch, RESULT_COLOR)
            if intended:
                self.status_label.config(
                    text=f"Status: Predicted '{ch}' | intended '{intended}' -> {'SAHI' if ok else 'galat'} "
                         f"| Score {self.free_hits}/{self.free_total}")
            else:
                self.status_label.config(text=f"Status: Predicted '{ch}'")
            self._log_prediction(res, intended, ok)
        self.free_round += 1
        self.root.after(FREE_ROUND_REST_MS, self._free_next, token)

    def free_events_round(self):
        return [{"event_type": r["event_type"], "index": r["index"],
                 "onset_perf_counter": r["onset_perf_counter"]} for r in self.free_events]

    def _free_next(self, token):
        if not self.free_active or token != self.run_token or self.running:
            return
        self._reset_grid_visual()
        self.start_run()

    def _log_prediction(self, res, intended="", ok=False):
        path = os.path.join(LOG_DIR, f"free_predictions_{BASE_SESSION_ID}.csv")
        new = not os.path.exists(path)
        with open(path, "a", newline="") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["round", "trial_id", "intended_letter", "predicted_letter", "correct",
                            "row", "col", "used", "total"])
            w.writerow([self.free_round + 1, self.trial_id, intended, res["letter"], int(ok) if intended else "",
                        res["row"] + 1, res["col"] + 1, res["used"], res["total"]])

    def _chars_for(self, event_type, idx):
        if event_type == "row":
            return [ch for ch in self.grid_chars[idx] if ch != "_"]
        else:
            return [self.grid_chars[r][idx] for r in range(ROWS) if self.grid_chars[r][idx] != "_"]

    def _highlight(self, event_type, idx, on):
        color = FLASH_COLOR if on else IDLE_BG
        fg = "#000000" if on else IDLE_FG
        if event_type == "row":
            for c in range(COLS):
                self.canvas.itemconfig(self.cell_rects[idx][c], fill=color)
                self.canvas.itemconfig(self.cell_texts[idx][c], fill=fg)
        else:
            for r in range(ROWS):
                self.canvas.itemconfig(self.cell_rects[r][idx], fill=color)
                self.canvas.itemconfig(self.cell_texts[r][idx], fill=fg)

    def _reset_grid_visual(self):
        for r in range(ROWS):
            for c in range(COLS):
                self.canvas.itemconfig(self.cell_rects[r][c], fill=IDLE_BG)
                self.canvas.itemconfig(self.cell_texts[r][c], fill=IDLE_FG)

    def _send_marker(self, event_type, idx, is_target):
        if self.lsl_outlet:
            label = f"{event_type}:{idx}:{'T' if is_target else 'N'}"
            try:
                self.lsl_outlet.push_sample([label])
            except Exception:
                pass

    def _save_log(self):
        if not self.log_rows:
            return
        filename = os.path.join(LOG_DIR, f"p300_events_session_{self.trial_id}.csv")
        fieldnames = ["session_id", "trial_id", "mode", "target", "sequence_num", "flash_index",
                      "event_type", "index", "chars", "is_target",
                      "onset_wall_time", "onset_perf_counter", "offset_perf_counter"]
        with open(filename, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(self.log_rows)
        self.info_label.config(text=f"Saved: {os.path.basename(filename)}  |  "
                                     f"{self._lsl_status_text()}")


if __name__ == "__main__":
    root = tk.Tk()
    app = P300Speller(root)
    root.mainloop()