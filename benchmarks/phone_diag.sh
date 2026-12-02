#!/system/bin/sh
# Phone state snapshot: uptime/load, memory, swap, temperature, our processes, recent low-memory kills.
uptime
grep -E "MemTotal|MemAvailable|SwapTotal|SwapFree" /proc/meminfo
echo "soc_temp=$(($(cat /sys/class/thermal/thermal_zone0/temp)/1000))C"
ps -A -o PID,RSS,%CPU,ARGS | grep -E "moss_td|litertlm" | grep -v grep
echo "--- recent kills (lmkd / oom)"
logcat -d -b all 2>/dev/null | grep -iE "lmkd|lowmemorykiller|oom_reaper|Killing .*moss|moss_td_engine" | tail -${1:-12}
