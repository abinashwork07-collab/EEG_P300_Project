import os
import sys
import signal
import subprocess
import time
from datetime import datetime


PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))

UI_SCRIPT = os.path.join(PROJECT_DIR, "ui", "p300_speller.py")
EEG_SCRIPT = os.path.join(PROJECT_DIR, "hardware", "esp32_connection.py")


def had_labelled(session_dir):
    """Session folder me koi labelled event file hai (is_target bhara hua)?"""
    import csv
    import glob
    for f in glob.glob(os.path.join(session_dir, "p300_events_session_*_t*.csv")):
        try:
            with open(f, newline="") as fh:
                for r in csv.DictReader(fh):
                    if r.get("is_target", "") != "":
                        return True
                    break
        except OSError:
            pass
    return False


def free_score(session_dir):
    """Free mode ka score (hits / rounds) agar is session me free mode chala."""
    import csv
    import glob
    hits = total = 0
    for f in glob.glob(os.path.join(session_dir, "free_predictions_*.csv")):
        with open(f, newline="") as fh:
            for r in csv.DictReader(fh):
                if not r.get("intended_letter"):
                    continue                      # (none) = koi label nahi, score me nahi gino
                total += 1
                hits += int(r.get("correct", 0) or 0)
    return hits, total


def stop_eeg_process(eeg_process):
    if eeg_process is None or eeg_process.poll() is not None:
        return
    print("Stopping EEG acquisition...")
    try:
        if os.name == "nt":
            eeg_process.send_signal(signal.CTRL_BREAK_EVENT)
        else:
            eeg_process.terminate()
        eeg_process.wait(timeout=3)
    except subprocess.TimeoutExpired:
        print("EEG process did not stop gracefully, forcing shutdown...")
        eeg_process.kill()
        eeg_process.wait()


def stop_ui_process(ui_process):
    if ui_process is not None and ui_process.poll() is None:
        print("Closing P300 UI window...")
        ui_process.terminate()
        try:
            ui_process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            ui_process.kill()


def main():
    print("=" * 60)
    print("EEG P300 PROJECT")
    print("=" * 60)

    session_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    print(f"\nSession ID: {session_id}")

    # Is session ka apna folder: data/sessions/<session_id>/ (raw EEG + saare letters ke events)
    session_dir = os.path.join(PROJECT_DIR, "data", "sessions", session_id)
    os.makedirs(session_dir, exist_ok=True)
    print(f"Session folder: {session_dir}")

    session_env = os.environ.copy()
    session_env["P300_SESSION_ID"] = session_id
    session_env["P300_SESSION_DIR"] = session_dir
    session_env["P300_NO_PLOT"] = "1"   # logger ka live graph band; UI hi dikhega
    session_env.pop("P300_MAX_SECONDS", None)   # purane test ka 25 s auto-stop yahan kabhi na chale

    eeg_process = None
    ui_process = None

    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0

    try:
        eeg_process = subprocess.Popen(
            [sys.executable, EEG_SCRIPT], creationflags=creationflags, env=session_env
        )
        time.sleep(2)
        ui_process = subprocess.Popen([sys.executable, UI_SCRIPT], env=session_env)

        print("\nBoth systems are running.")
        ui_process.wait()

    except KeyboardInterrupt:
        print("\nStopping session (Ctrl+C received)...")

    finally:
        stop_eeg_process(eeg_process)
        stop_ui_process(ui_process)
        print("\nSession stopped.")

    # Session khatam -> graphs: (1) is session ka, (2) saare achhe sessions ka jama
    time.sleep(1)
    hits, total = free_score(session_dir)
    if total:
        print(f"\nFree mode score: {hits} / {total} letters sahi ({100 * hits / total:.0f}%)")
    import glob
    if glob.glob(os.path.join(session_dir, "free_predictions_*.csv")):
        print("\nFree-mode graph: har picked letter ka peak point (band karo)...")
        subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "ml", "free_plot.py"), session_id])
    if had_labelled(session_dir):
        print("\nGraph 1: is session ka P300 vs NON-P300 (band karo to dusra khulega)...")
        subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "ml", "erp_plot.py"), session_id])
        print("\nGraph 2: saare achhe sessions ka jama graph...")
        subprocess.run([sys.executable, os.path.join(PROJECT_DIR, "ml", "erp_all.py")])
        print("\nAb model train karo (naye data ke saath):")
        print("    python ml\\train_real.py")
    elif not total and not glob.glob(os.path.join(session_dir, "free_predictions_*.csv")):
        print("\n(Is session me labelled data nahi tha - koi graph nahi.)")


if __name__ == "__main__":
    main()