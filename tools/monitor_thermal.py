"""Thermal + load watchdog (Windows, no admin required).

CPU temperature is not exposed through WMI on most Windows machines without a
driver, so we watch the clock instead: throttling shows up as current clock
dropping below max while load is high.

Writes logs/thermal.csv (machine) and logs/thermal.log (readable).
"""
import csv
import os
import subprocess
import time
from datetime import datetime

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "logs", "thermal.csv")
INTERVAL = 30
GPU_WARN = 85


def run(cmd, timeout=15):
    try:
        return subprocess.run(cmd, capture_output=True, text=True,
                              timeout=timeout, errors="replace").stdout
    except Exception:
        return ""


def gpu_stats():
    q = ("temperature.gpu,utilization.gpu,memory.used,power.draw,clocks.sm")
    out = run(["nvidia-smi", f"--query-gpu={q}", "--format=csv,noheader,nounits"]).strip()
    if not out:
        return None
    v = [x.strip() for x in out.split(",")]
    try:
        return dict(temp=float(v[0]), util=float(v[1]), mem=float(v[2]),
                    power=float(v[3]) if v[3] not in ("N/A", "") else None,
                    clock=float(v[4]) if v[4] not in ("N/A", "") else None)
    except Exception:
        return None


def cpu_speed():
    out = run(["wmic", "cpu", "get", "CurrentClockSpeed,MaxClockSpeed,LoadPercentage", "/value"])
    vals = {}
    for line in out.replace("\r", "").split("\n"):
        if "=" in line:
            k, v = line.split("=", 1)
            v = v.strip()
            if v.isdigit():
                vals[k.strip()] = float(v)
    return vals.get("CurrentClockSpeed"), vals.get("MaxClockSpeed"), vals.get("LoadPercentage")


def main():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    new = not os.path.exists(OUT)
    f = open(OUT, "a", newline="")
    w = csv.writer(f)
    if new:
        w.writerow(["time", "gpu_temp", "gpu_util", "gpu_mem", "gpu_power",
                    "gpu_clock", "cpu_load", "cpu_clock", "cpu_max", "note"])
    print(f"watchdog -> {OUT} every {INTERVAL}s", flush=True)
    while True:
        g = gpu_stats()
        cc, cm, cl = cpu_speed()
        note = ""
        row = [datetime.now().strftime("%H:%M:%S")]
        if g:
            row += [f"{g['temp']:.0f}", f"{g['util']:.0f}", f"{g['mem']:.0f}",
                    f"{g['power']:.0f}" if g["power"] else "",
                    f"{g['clock']:.0f}" if g["clock"] else ""]
        else:
            row += ["", "", "", "", ""]
        row += [f"{cl:.0f}" if cl else "", f"{cc:.0f}" if cc else "",
                f"{cm:.0f}" if cm else "", ""]

        msg = row[0]
        if g:
            msg += (f" gpu {g['temp']:.0f}C {g['util']:.0f}% "
                    f"{g['mem']:.0f}MB" + (f" {g['power']:.0f}W" if g["power"] else ""))
        if cl:
            msg += f" | cpu {cl:.0f}%"
            if cc and cm:
                msg += f" {cc:.0f}/{cm:.0f}MHz"
        if g and g["temp"] >= GPU_WARN:
            note = "GPU_HOT"
            msg += f"  !! GPU >= {GPU_WARN}C"
        if cc and cm and cl and cl > 70 and cc < 0.85 * cm:
            note = (note + ";CPU_THROTTLE").strip(";")
            msg += f"  !! CPU throttling {cc:.0f}/{cm:.0f}MHz at {cl:.0f}%"
        row[-1] = note
        w.writerow(row)
        f.flush()
        print(msg, flush=True)
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
