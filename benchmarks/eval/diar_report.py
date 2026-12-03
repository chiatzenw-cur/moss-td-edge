"""Progress + ETA for phone_diar.sh runs (engine long-audio on meetings), plus local download progress.

python benchmarks/eval/diar_report.py [--wait SECONDS] --meetings ami_IS1009a:14.0 ami_ES2004a:17.5 ...
(name:minutes). ETA assumes the measured RTF of finished meetings (else 0.7).
"""
import argparse
import datetime as dt
import os
import re
import subprocess
import time

ADB = r"E:\MOSS-TD-EDGE\tools\platform-tools\adb.exe"
TAR = r"E:\MOSS-TD-EDGE\data\aishell4\test.tar.gz"
TAR_SIZE = 5241010904


def sh(cmd):
    return subprocess.run([ADB, "shell", cmd], capture_output=True, text=True, timeout=60).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", type=float, default=0)
    ap.add_argument("--meetings", nargs="+", required=True)
    a = ap.parse_args()
    if a.wait:
        time.sleep(a.wait)
    temp = int(sh("cat /sys/class/thermal/thermal_zone0/temp").strip() or 0) // 1000
    rtfs, rows, remain = [], [], 0.0
    for spec in a.meetings:
        name, mins = spec.split(":")
        mins = float(mins)
        log = sh(f"cat /data/local/tmp/moss/diar/{name}.log 2>/dev/null")
        done = "E2E" in log
        m = re.search(r"rtf=([\d.]+)", log)
        if done and m:
            rtfs.append(float(m.group(1)))
        wins = re.findall(r"\[win\s*\d+\]\s*[\d.]+-([\d.]+) s", log)
        pos = float(wins[-1]) / 60 if wins else 0.0
        rows.append((name, mins, done, pos, m.group(1) if (done and m) else "-"))
    rtf = sum(rtfs) / len(rtfs) if rtfs else 0.7
    print(f"now={dt.datetime.now():%H:%M} soc={temp}C")
    for name, mins, done, pos, r in rows:
        st = f"done, RTF {r}" if done else (f"running, {pos:.1f}/{mins:.1f} min decoded" if pos else
                                           ("starting" if sh(f"ls /data/local/tmp/moss/diar/{name}.log 2>/dev/null").strip()
                                            else "queued"))
        if not done:
            remain += (mins - pos) * 60 * rtf + (60 if not pos else 0)
        print(f"  {name:16s} {mins:5.1f} min  {st}")
    eta = dt.datetime.now() + dt.timedelta(seconds=remain)
    print(f"remaining ~{remain / 60:.0f} min -> ETA {eta:%H:%M} (RTF used {rtf:.2f})")
    if os.path.exists(TAR):
        sz = os.path.getsize(TAR)
        print(f"AISHELL-4 download: {sz / 1e9:.2f} / {TAR_SIZE / 1e9:.2f} GB ({100 * sz / TAR_SIZE:.0f}%)")


if __name__ == "__main__":
    main()
