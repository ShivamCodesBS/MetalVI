#!/bin/zsh
# One heavy job at a time on this 16 GiB Mac: an agent's cargo build or test, or the lead's game run.
#   locked.sh <command> [args...]
# Waits for the lock (the directory HEAVY.lock here; a lock whose holder is gone is taken over) and
# for no game to be running, runs the command, lets the lock go. Exit code: the command's (75: gave
# up waiting after an hour).
L=${0:A:h}/HEAVY.lock
n=0
until mkdir "$L" 2>/dev/null; do
  p=$(cat "$L/pid" 2>/dev/null)
  if [ -n "$p" ] && ! ps -p "$p" > /dev/null 2>&1; then rm -rf "$L"; continue; fi
  sleep 3; n=$((n+3))
  if [ $n -gt 3600 ]; then echo "locked.sh: gave up waiting for $(cat "$L/what" 2>/dev/null)"; exit 75; fi
done
echo $$ > "$L/pid"; echo "$*" | cut -c1-200 > "$L/what"
trap 'rm -rf "$L"' EXIT INT TERM
# (Anchored at the start of the command line: a shell command that merely names the game's path is not a game.)
while pgrep -f '^[^ ]*xhost[^ ]* [^ ]*game_scarlett_master[.]exe' > /dev/null; do sleep 3; done
"$@"
