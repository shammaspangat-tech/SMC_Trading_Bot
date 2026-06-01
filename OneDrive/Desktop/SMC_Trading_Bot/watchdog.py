"""
watchdog.py — VPS process watchdog + auto-restart
==================================================
Run this as a SEPARATE process on your VPS. It monitors main.py
and restarts it if it crashes or freezes.

Usage on VPS (Linux):
    # Start watchdog in background (survives SSH disconnect):
    nohup python watchdog.py --script "python core/main.py --strategy ema_adx" &

    # Or use systemd (recommended for production):
    # See: DEPLOY.md for systemd service file

Usage on Windows:
    python watchdog.py --script "python core/main.py"
"""

import argparse
import os
import signal
import subprocess
import sys
import time
from datetime import datetime


LOG_FILE        = "watchdog.log"
MAX_CRASHES     = 5      # stop trying after this many crashes in one day
RESTART_DELAY   = 30     # seconds between crash and restart
FREEZE_TIMEOUT  = 300    # seconds without any output = assumed frozen
HEARTBEAT_FILE  = "watchdog_heartbeat.txt"


def _log(msg):
    ts  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line)
    with open(LOG_FILE, "a") as f:
        f.write(line + "\n")


def _write_heartbeat():
    with open(HEARTBEAT_FILE, "w") as f:
        f.write(datetime.now().isoformat())


def run_watchdog(script_cmd, working_dir=None):
    _log(f"Watchdog started | cmd: {script_cmd}")
    crashes_today   = 0
    last_crash_date = datetime.now().date()
    proc            = None

    def _start():
        _log(f"Starting: {script_cmd}")
        return subprocess.Popen(
            script_cmd,
            shell=True,
            cwd=working_dir or os.path.dirname(os.path.abspath(__file__)),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )

    proc = _start()
    last_output_time = time.time()

    while True:
        try:
            # Read output line-by-line with timeout
            line = None
            if proc.stdout:
                import select
                ready, _, _ = select.select([proc.stdout], [], [], 1.0)
                if ready:
                    line = proc.stdout.readline()

            if line:
                print(line, end="")  # echo to watchdog stdout
                last_output_time = time.time()
                _write_heartbeat()

            # Check if process died
            ret = proc.poll()
            if ret is not None:
                _log(f"Process exited with code {ret}")

                # Reset daily crash counter
                today = datetime.now().date()
                if today != last_crash_date:
                    crashes_today   = 0
                    last_crash_date = today

                crashes_today += 1
                if crashes_today > MAX_CRASHES:
                    _log(f"❌ {MAX_CRASHES} crashes today — stopping watchdog. Check logs.")
                    break

                _log(f"Restarting in {RESTART_DELAY}s… (crash #{crashes_today} today)")
                time.sleep(RESTART_DELAY)
                proc             = _start()
                last_output_time = time.time()
                continue

            # Freeze detection (no output for FREEZE_TIMEOUT seconds)
            elapsed = time.time() - last_output_time
            if elapsed > FREEZE_TIMEOUT:
                _log(f"⚠️ No output for {elapsed:.0f}s — process may be frozen. Killing…")
                try:
                    proc.kill()
                    proc.wait(timeout=10)
                except Exception as e:
                    _log(f"Kill failed: {e}")
                _log(f"Restarting frozen process…")
                time.sleep(5)
                proc             = _start()
                last_output_time = time.time()

        except KeyboardInterrupt:
            _log("Watchdog stopped by user.")
            if proc and proc.poll() is None:
                proc.terminate()
            break
        except Exception as e:
            _log(f"Watchdog error: {e}")
            time.sleep(5)


if __name__ == "__main__":
    # Windows doesn't have select.select for pipes — use threading fallback
    if sys.platform == "win32":
        import threading
        import queue

        _original_run = run_watchdog
        def run_watchdog(script_cmd, working_dir=None):
            _log(f"Watchdog started (Windows mode) | cmd: {script_cmd}")
            crashes_today   = 0
            last_crash_date = datetime.now().date()

            def _start():
                _log(f"Starting: {script_cmd}")
                return subprocess.Popen(
                    script_cmd, shell=True,
                    cwd=working_dir or os.path.dirname(os.path.abspath(__file__)),
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1,
                )

            proc = _start()

            def _reader(p, q):
                for line in p.stdout:
                    q.put(line)
                q.put(None)

            q   = queue.Queue()
            t   = threading.Thread(target=_reader, args=(proc, q), daemon=True)
            t.start()
            last_output_time = time.time()

            while True:
                try:
                    line = q.get(timeout=1.0)
                    if line is not None:
                        print(line, end="")
                        last_output_time = time.time()
                        _write_heartbeat()
                    else:
                        # Process finished
                        ret = proc.wait()
                        _log(f"Process exited ({ret})")
                        today = datetime.now().date()
                        if today != last_crash_date:
                            crashes_today = 0; last_crash_date = today
                        crashes_today += 1
                        if crashes_today > MAX_CRASHES:
                            _log(f"❌ {MAX_CRASHES} crashes today — stopping."); break
                        _log(f"Restarting in {RESTART_DELAY}s…")
                        time.sleep(RESTART_DELAY)
                        proc = _start()
                        q    = queue.Queue()
                        t    = threading.Thread(target=_reader, args=(proc, q), daemon=True)
                        t.start()
                        last_output_time = time.time()
                except queue.Empty:
                    elapsed = time.time() - last_output_time
                    if elapsed > FREEZE_TIMEOUT:
                        _log(f"⚠️ Frozen ({elapsed:.0f}s) — killing…")
                        proc.kill(); proc.wait()
                        proc = _start()
                        q    = queue.Queue()
                        t    = threading.Thread(target=_reader, args=(proc, q), daemon=True)
                        t.start()
                        last_output_time = time.time()
                except KeyboardInterrupt:
                    _log("Stopped."); proc.terminate(); break

    p = argparse.ArgumentParser(description="SMC Bot VPS Watchdog")
    p.add_argument("--script",  default="python core/main.py --strategy ema_adx")
    p.add_argument("--dir",     default=None, help="Working directory")
    args = p.parse_args()
    run_watchdog(args.script, args.dir)
