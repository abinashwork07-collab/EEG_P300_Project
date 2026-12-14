"""
ml/paths.py
===========
Ek hi jagah jahan se saare scripts session folders dhoondhte hain.

Naya layout:   data/sessions/<session_id>/eeg_raw_session_<id>.csv
                                          p300_events_session_<id>_tNN.csv
Purana layout: data/eeg_raw_session_<id>.csv  (abhi bhi padha jaata hai)
"""

import glob
import os

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
SESSIONS_DIR = os.path.join(DATA_DIR, "sessions")


def session_folder(sid):
    """Session ka folder (naya layout pehle, warna purana data/)."""
    new = os.path.join(SESSIONS_DIR, sid)
    if os.path.isdir(new):
        return new
    return DATA_DIR


def all_raw_files():
    files = glob.glob(os.path.join(SESSIONS_DIR, "*", "eeg_raw_session_*.csv"))
    files += glob.glob(os.path.join(DATA_DIR, "eeg_raw_session_*.csv"))
    return [f for f in files if os.path.getsize(f) > 200]


def newest_raw_file():
    files = all_raw_files()
    return max(files, key=os.path.getmtime) if files else None


def sid_from_raw(path):
    return os.path.basename(path)[len("eeg_raw_session_"):-4]


def event_files(sid):
    folder = session_folder(sid)
    return sorted(glob.glob(os.path.join(folder, f"p300_events_session_{sid}_t*.csv")))


def raw_file(sid):
    return os.path.join(session_folder(sid), f"eeg_raw_session_{sid}.csv")