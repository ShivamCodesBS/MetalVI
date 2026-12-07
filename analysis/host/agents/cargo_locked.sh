#!/bin/zsh
# An agent's cargo command, one at a time across all agents and never beside a game run:
#   cargo_locked.sh <directory to run in> <cargo arguments...>     (at most 4 jobs)
export PATH=/opt/homebrew/opt/rustup/bin:$PATH DEVELOPER_DIR=${DEVELOPER_DIR:-/Applications/Xcode.app/Contents/Developer}
cd "$1" || exit 2; shift
exec ${0:A:h}/locked.sh nice -n 5 cargo "$@" -j4
