#!/bin/bash
# Samples power every $2 seconds (default 5) into $1 as: unix_time,gpu_power_w[,module_power_w]
# On Grace Hopper the module power covers GPU + Grace CPU + LPDDR5X, the best whole-node
# energy reading available to a job. Runs until killed.
out="$1"; interval="${2:-5}"
fields="power.draw"
for candidate in module.power.draw.average module.power.draw; do
  value="$(nvidia-smi --query-gpu="$candidate" --format=csv,noheader,nounits 2>/dev/null | head -1)"
  if [[ -n "$value" && "$value" != *"N/A"* && "$value" != *"nvalid"* && "$value" != *"ot supported"* ]]; then
    fields="power.draw,$candidate"
    break
  fi
done
echo "# unix_time,${fields//./_} (W), interval ${interval}s, host $(hostname)" >> "$out"
while true; do
  line="$(nvidia-smi --query-gpu="$fields" --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')"
  [[ -n "$line" ]] && echo "$(date +%s),$line" >> "$out"
  sleep "$interval"
done
