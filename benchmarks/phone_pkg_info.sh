#!/system/bin/sh
# Version / install info for an installed package.  sh phone_pkg_info.sh com.google.ai.edge.gallery
dumpsys package "${1:-com.google.ai.edge.gallery}" > /data/local/tmp/pkg.txt 2>/dev/null
grep -E "versionName|versionCode|lastUpdateTime|firstInstallTime|installerPackageName" /data/local/tmp/pkg.txt | head -6
