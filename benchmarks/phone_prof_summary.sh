#!/system/bin/sh
# Print the per-node-type summary and top ops for one signature from a benchmark_model op profile.
#   sh phone_prof_summary.sh draft_prof_raw.log propose
F=${1:-draft_prof_raw.log}; S=${2:-propose}
awk -v s="name: $S) profile" '
  /Operator-wise Profiling Info for Regular Benchmark Runs/ {reg=1}
  reg && index($0, s) {on=1}
  on && /Top by Computation Time/ {top=1; n=0}
  on && top && n < 16 {print; n++}
  on && /Summary by node type/ {summ=1; top=0}
  on && summ {print; m++; if (m > 22) exit}
' "$F"
