"""
hardware/esp32_connection.py

Reads ADS1115 data from ESP32, logs to CSV, and shows a live
rolling graph of the signal while recording.

Current ESP32 output format:
    ADC: 3136   Voltage: 0.5880 V
"""

import os
import signal
import serial
import time
import csv
from collections import deque
from datetime import datetime

import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt


# ============================================================
# WINDOWS CTRL+C / CTRL+BREAK
# ============================================================

def _handle_break(signum, frame):
    raise KeyboardInterrupt

if os.name == "nt":
    signal.signal(signal.SIGBREAK, _handle_break)


# ============================================================
# SETTINGS
# ============================================================

def find_esp32_port(default="COM5"):
    """Auto-detect the ESP32 (CP210x USB-serial) COM port.
    Priority: ESP32_PORT env variable > auto-detected CP210x port > default."""
    env_port = os.environ.get("ESP32_PORT")
    if env_port:
        return env_port
    try:
        from serial.tools import list_ports
        for p in list_ports.comports():
            text = f"{p.description} {p.manufacturer}".upper()
            if "CP210" in text or "SILICON LAB" in text:
                return p.device
    except Exception:
        pass
    return default


PORT = find_esp32_port()
BAUD_RATE = 115200

# main.py session folder deta hai (data/sessions/<id>); standalone chalao to data/
DATA_DIR = os.environ.get("P300_SESSION_DIR") or os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)

SESSION_ID = os.environ.get(
    "P300_SESSION_ID",
    datetime.now().strftime("%Y%m%d_%H%M%S")
)

# Live graph settings
PLOT_WINDOW_SECONDS = 5      # how many seconds of signal stay visible
PLOT_REFRESH_EVERY_N = 10    # redraw the plot every N samples (~25-40Hz refresh at 250SPS)
PLOT_MIN_SPAN_V = 0.050      # y-axis never zooms tighter than 50 mV, so a flat signal LOOKS flat


def connect_esp32():
    try:
        esp32 = serial.Serial(PORT, BAUD_RATE, timeout=1)
        time.sleep(2)
        esp32.reset_input_buffer()
        print(f"ESP32 connected on {PORT}")
        print(f"Baud rate: {BAUD_RATE}")
        return esp32
    except serial.SerialException as e:
        print(f"Could not connect to ESP32: {e}")
        return None


def parse_line(line):
    """Expects: 'ADC: 3136   Voltage: 0.5880 V'
    Requires BOTH adc_value and voltage to be present - a line with
    only the ADC part (e.g. cut off mid-transmission) is rejected
    rather than half-parsed, so every sample we keep has consistent
    units (this also keeps the live graph from mixing raw ADC counts
    and volts on the same scale, which produced misleading spikes).
    """
    try:
        if not line.startswith("ADC:"):
            return None
        parts = line.split()
        if "Voltage:" not in parts:
            return None
        voltage_index = parts.index("Voltage:")
        if voltage_index + 1 >= len(parts):
            return None
        adc_value = int(parts[1])
        voltage = float(parts[voltage_index + 1])
        return adc_value, voltage
    except (ValueError, TypeError, IndexError):
        return None


def read_sample(esp32, sample_number):
    try:
        raw_line = esp32.readline().decode("utf-8", errors="ignore").strip()
    except Exception as e:
        print(f"Read error: {e}")
        return None

    if not raw_line:
        return None

    receive_time = time.perf_counter()
    parsed = parse_line(raw_line)

    if parsed is None:
        return None

    adc_value, voltage = parsed

    return {
        "perf_counter_ts": receive_time,
        "wall_time": datetime.now().isoformat(),
        "sample_number": sample_number,
        "adc_value": adc_value,
        "voltage": voltage
    }


def setup_live_plot():
    plt.ion()
    fig, ax = plt.subplots(figsize=(9, 4))
    line, = ax.plot([], [], lw=1)
    ax.set_xlabel("Time (s, relative)")
    ax.set_ylabel("Voltage (V)")
    ax.set_title("Live EEG signal (ADS1115 A0)")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    # Force the window to actually appear right away, before any data arrives
    plt.show(block=False)
    fig.canvas.draw()
    fig.canvas.flush_events()

    return fig, ax, line


def update_live_plot(ax, line, times, values):
    if not times:
        return
    t0 = times[0]
    rel_times = [t - t0 for t in times]
    line.set_data(rel_times, values)

    # Keep the y-axis at least PLOT_MIN_SPAN_V wide, centred on the signal.
    # Pure autoscale zooms in on ADC quantisation steps (2 mV) and makes a
    # perfectly flat signal look like huge spikes.
    lo, hi = min(values), max(values)
    mid = (lo + hi) / 2
    half = max((hi - lo) / 2 * 1.1, PLOT_MIN_SPAN_V / 2)
    ax.set_ylim(mid - half, mid + half)
    ax.set_xlim(0, max(rel_times[-1], 1))
    ax.figure.canvas.draw_idle()
    ax.figure.canvas.flush_events()
    plt.pause(0.001)  # lets the GUI event loop process/redraw without blocking


def main():
    print(f"Session ID: {SESSION_ID}")

    esp32 = connect_esp32()
    if esp32 is None:
        return

    filename = os.path.join(DATA_DIR, f"eeg_raw_session_{SESSION_ID}.csv")
    print(f"Logging to: {filename}")
    print("Reading ESP32 data... Press Ctrl+C to stop (or close the graph window).")

    fieldnames = ["perf_counter_ts", "wall_time", "sample_number", "adc_value", "voltage"]

    sample_count = 0
    invalid_count = 0
    start_time = time.perf_counter()
    # P300_MAX_SECONDS set ho to itne second baad apne aap ruk jaata hai
    try:
        max_seconds = float(os.environ.get("P300_MAX_SECONDS", "0"))
    except ValueError:
        max_seconds = 0.0

    # main.py sets P300_NO_PLOT=1 so the logger runs without its own window
    show_plot = os.environ.get("P300_NO_PLOT") != "1"
    fig = ax = line = None
    if show_plot:
        fig, ax, line = setup_live_plot()

    # Rolling buffers - only keep the last PLOT_WINDOW_SECONDS worth for the graph
    # (the full data still goes to CSV regardless of what's shown on screen)
    time_buf = deque()
    value_buf = deque()

    try:
        with open(filename, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()

            while True:
                # Stop cleanly if the graph window was closed
                if show_plot and not plt.fignum_exists(fig.number):
                    print("\nGraph window closed - stopping acquisition...")
                    break

                if max_seconds and (time.perf_counter() - start_time) >= max_seconds:
                    print(f"\nAuto-stop after {max_seconds:.0f} s")
                    break

                sample = read_sample(esp32, sample_count)

                if sample is not None:
                    writer.writerow(sample)
                    sample_count += 1

                    plot_value = sample["voltage"]  # always volts now - parse_line guarantees this is set
                    time_buf.append(sample["perf_counter_ts"])
                    value_buf.append(plot_value)

                    # drop old points outside the rolling window
                    while time_buf and (time_buf[-1] - time_buf[0]) > PLOT_WINDOW_SECONDS:
                        time_buf.popleft()
                        value_buf.popleft()

                    if show_plot and sample_count % PLOT_REFRESH_EVERY_N == 0:
                        update_live_plot(ax, line, list(time_buf), list(value_buf))

                    if sample_count % 50 == 0:
                        f.flush()
                        print(f"Samples logged: {sample_count}")

                else:
                    invalid_count += 1

    except KeyboardInterrupt:
        print(
            f"\nStopping..."
            f"\nValid samples: {sample_count}"
            f"\nInvalid/ignored lines: {invalid_count}"
            f"\nSaved to: {filename}"
        )

    finally:
        elapsed = time.perf_counter() - start_time
        if elapsed > 0 and sample_count:
            print(f"\nRecorded {sample_count} samples in {elapsed:.1f} s "
                  f"-> average sample rate {sample_count / elapsed:.1f} Hz")
        esp32.close()
        if show_plot:
            plt.ioff()
        print("ESP32 connection closed.")


if __name__ == "__main__":
    main()