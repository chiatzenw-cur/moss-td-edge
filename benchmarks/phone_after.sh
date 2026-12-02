#!/system/bin/sh
# Wait for a marker file, then run a script (keeps long phone jobs chained without an adb session).
#   adb shell "cd /data/local/tmp/vv && nohup sh phone_after.sh asr_mossv2_en_us.done phone_asr_matrix.sh > matrix.out 2>&1 < /dev/null &"
cd /data/local/tmp/vv
while [ ! -f "$1" ]; do sleep 10; done
shift
sh "$@"
