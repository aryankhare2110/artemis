#!/bin/bash
# Writes jobs.json every 30 s: our python jobs on this server, on nay and prajna.
cd "$(dirname "$0")"
while true; do
  {
    echo '{"at": "'"$(date '+%Y-%m-%d %H:%M:%S')"'", "jobs": ['
    first=1
    emit() { [ $first -eq 0 ] && echo ','; first=0; printf '{"host": "%s", "pid": "%s", "elapsed": "%s", "cmd": %s}' "$1" "$2" "$3" "$(printf '%s' "$4" | python3 -c 'import json,sys; print(json.dumps(sys.stdin.read()[:160]))')"; }
    while read -r pid et cmd; do emit "server" "$pid" "$et" "$cmd"; done < <(ps -u "$USER" -o pid=,etime=,args= | grep -E "wildreid/bin/python scripts|-m reid" | grep -v grep)
    for h in nay prajna; do
      while read -r pid et cmd; do [ -n "$pid" ] && emit "$h" "$pid" "$et" "$cmd"; done < <(timeout 10 ssh -o BatchMode=yes -o ConnectTimeout=5 $h 'ps -u $USER -o pid=,etime=,args= | grep -E "wildreid_nay/bin/python|envs/wildreid" | grep -v grep' 2>/dev/null)
    done
    echo ']}'
  } > jobs.json.tmp && mv jobs.json.tmp jobs.json
  sleep 30
done
