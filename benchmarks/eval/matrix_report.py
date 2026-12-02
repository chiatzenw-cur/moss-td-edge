"""Progress + ETA for the phone ASR matrix (benchmarks/phone_asr_matrix.sh).

python benchmarks/eval/matrix_report.py [--wait SECONDS]
Waits (optional), reads phone_asr_status.sh over adb, prints a table and an ETA. Per-clip time for queued runs uses
that model's measured mean if any language has started, else a guess (marked '~').
"""
import argparse
import datetime as dt
import subprocess
import time

ADB = r"E:\MOSS-TD-EDGE\tools\platform-tools\adb.exe"
N = 100
COOL_S = 120                     # typical cool-down gate per run
GUESS = {"gemma3n_e2b": 15.0, "gemma4_e4b": 25.0, "mossv2b": 10.0, "mossv2": 10.0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wait", type=float, default=0)
    a = ap.parse_args()
    if a.wait:
        time.sleep(a.wait)
    out = subprocess.run([ADB, "shell", "sh", "/data/local/tmp/vv/phone_asr_status.sh"],
                         capture_output=True, text=True, timeout=60).stdout.strip().splitlines()
    head, rows = out[0], [r.split() for r in out[1:] if len(r.split()) == 6]
    means = {}
    for t, _, n, _, m, _ in rows:
        if m != "-" and int(n) > 0:
            means.setdefault(t, []).append(float(m))
    remain = 0.0
    print(head)
    print(f"{'run':14s} {'lang':12s} {'clips':>7s} {'err':>4s} {'s/clip':>7s}  state")
    for t, lang, n, e, m, st in rows:
        n = int(n)
        per = float(m) if m != "-" else (sum(means[t]) / len(means[t]) if t in means else GUESS.get(t, 15.0))
        est = "" if (m != "-" or t in means) else "~"
        if st != "done":
            remain += (N - n) * per + (COOL_S if st == "queued" else 0)
        print(f"{t:14s} {lang:12s} {n:4d}/{N} {e:>4s} {m:>7s}  {st}{'' if st == 'done' else f' (est {est}{per:.0f} s/clip)'}")
    eta = dt.datetime.now() + dt.timedelta(seconds=remain)
    print(f"remaining ~{remain / 60:.0f} min -> ETA {eta:%H:%M} (host clock)")


if __name__ == "__main__":
    main()
