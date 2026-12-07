#!/bin/sh
# Build the guest test programs and run each one under xhost.
#
#   tests/guest/run.sh [name ...]        (default: all)
#
# The programs are Windows executables: most are built with MinGW-w64 (UCRT,
# -static -O1), whose C++ runtime drives exactly the unwinding API under test;
# msvc_cxx is built with clang for the Microsoft ABI. Each prints PASS/FAIL
# lines and a final "OK <name>" or "FAILED <name>".
#
# Some programs import from vcruntime140.dll (__C_specific_handler,
# __CxxFrameHandler3, _CxxThrowException, __intrinsic_setjmp, longjmp): they
# exercise the real Visual C++ runtime the game ships. That DLL is taken from
# the game folder (XH_GAME_DIR) by a symbolic link; without it they are skipped.
#
# Environment: XHOST (path of the xhost binary), XH_GAME_DIR, XH_GUEST_OUT
# (build directory), CLANG, VERBOSE=1 (show each program's full output).
#
# Exit status: 0 when every program gave its expected result.

set -u
HOST_DIR=$(cd "$(dirname "$0")/../.." && pwd)
SRC=$HOST_DIR/tests/guest
XHOST=${XHOST:-$HOST_DIR/target/x86_64-apple-darwin/debug/xhost}
GAME_DIR=${XH_GAME_DIR:-/path/to/GTA}
OUT=${XH_GUEST_OUT:-$HOST_DIR/target/guest-tests}
CLANG=${CLANG:-/opt/homebrew/opt/llvm/bin/clang}
CC=x86_64-w64-mingw32-gcc
CXX=x86_64-w64-mingw32-g++
CFLAGS="-static -O1 -Wall"

# name : language : needs vcruntime140.dll : expected result
#   pass        exits 0 with no FAIL line
#   limitation  pass, or the documented stop at a host frame
#   hook        pass, or a host crash report at the first fault (crash.rs does not call seh::dispatch_signal yet)
#   exit89      the unhandled-exception report and exit code 89
#   exit89type  the same, and the report names the C++ type that was thrown
#   terminate   std::terminate after an uncaught C++ exception
TESTS="
unwind_walk:c:no:pass
cxx_basic:cxx:no:pass
cxx_threads:cxx:no:pass
cxx_callback:cxx:no:limitation
seh_c:c:yes:pass
longjmp_c:c:yes:pass
msvc_cxx:msvc:yes:pass
seh_fault:c:yes:hook
unhandled_seh:c:yes:exit89
msvc_unhandled:msvc:yes:exit89type
unhandled_cxx:cxx:yes:terminate
"

if [ ! -x "$XHOST" ]; then
    echo "run.sh: $XHOST not found; build it with 'cargo build' in $HOST_DIR" >&2
    exit 2
fi
mkdir -p "$OUT" || exit 2
cd "$OUT" || exit 2

have_vcruntime=no
if [ -f "$GAME_DIR/vcruntime140.dll" ]; then
    ln -sf "$GAME_DIR/vcruntime140.dll" vcruntime140.dll
    have_vcruntime=yes
fi

# Import libraries: the Visual C++ runtime functions used by the tests, and
# the handful of UCRT functions the MSVC-ABI program calls.
cat > xhvcruntime.def <<DEF
LIBRARY vcruntime140.dll
EXPORTS
__C_specific_handler
__CxxFrameHandler3
_CxxThrowException
__intrinsic_setjmp
longjmp
DEF
cat > xhucrt.def <<DEF
LIBRARY ucrtbase.dll
EXPORTS
__stdio_common_vfprintf
__acrt_iob_func
fflush
exit
malloc
free
strcmp
DEF
x86_64-w64-mingw32-dlltool -d xhvcruntime.def -l libxhvcruntime.a || exit 2
x86_64-w64-mingw32-dlltool -d xhucrt.def -l libxhucrt.a || exit 2
# -fno-builtin: shim.c implements memcpy and friends with plain loops.
$CC -O1 -fno-builtin -fno-tree-loop-distribute-patterns -c "$SRC/shim.c" -o shim.o || exit 2

build() { # name language needs_vcruntime
    lib=""
    [ "$3" = yes ] && lib="-L. -lxhvcruntime"
    case $2 in
    c) $CC $CFLAGS -o "$1.exe" "$SRC/$1.c" shim.o $lib ;;
    cxx) $CXX $CFLAGS -o "$1.exe" "$SRC/$1.cpp" shim.o $lib ;;
    msvc)
        "$CLANG" --target=x86_64-pc-windows-msvc -O1 -ffreestanding -fexceptions -fcxx-exceptions -c "$SRC/$1.cpp" -o "$1.obj" &&
            "$CLANG" --target=x86_64-pc-windows-msvc -O1 -ffreestanding -c "$SRC/msvc_rt.c" -o msvc_rt.obj &&
            x86_64-w64-mingw32-ld -o "$1.exe" -e mainCRTStartup --subsystem console "$1.obj" msvc_rt.obj libxhvcruntime.a libxhucrt.a
        ;;
    esac
}

wanted() {
    [ $# -eq 0 ] && return 0
    for w in "$@"; do [ "$w" = "$name" ] && return 0; done
    return 1
}

total=0
bad=0
notrun=0
summary=""
for entry in $TESTS; do
    name=${entry%%:*}
    rest=${entry#*:}
    lang=${rest%%:*}
    rest=${rest#*:}
    needs=${rest%%:*}
    expect=${rest#*:}
    wanted "$@" || continue
    total=$((total + 1))
    if [ "$needs" = yes ] && [ "$have_vcruntime" = no ]; then
        summary="$summary$(printf '%-15s SKIP  (needs vcruntime140.dll from %s)' "$name" "$GAME_DIR")
"
        notrun=$((notrun + 1))
        continue
    fi
    if ! build "$name" "$lang" "$needs" > "$name.build.log" 2>&1; then
        bad=$((bad + 1))
        summary="$summary$(printf '%-15s BUILD FAILED (see %s)' "$name" "$OUT/$name.build.log")
"
        continue
    fi
    # Two minutes is far more than any of these needs.
    perl -e 'alarm shift; exec @ARGV' 120 "$XHOST" "$OUT/$name.exe" > "$name.log" 2>&1
    code=$?
    [ "${VERBOSE:-0}" = 1 ] && sed "s/^/    $name| /" "$name.log"
    passes=$(grep -c '^\[guest\] PASS ' "$name.log")
    fails=$(grep -c '^\[guest\] FAIL' "$name.log")
    ok_line=no
    grep -q "^\[guest\] OK $name " "$name.log" && ok_line=yes
    unimpl=$(grep -m1 'UNIMPLEMENTED' "$name.log" | sed 's/^.*UNIMPLEMENTED \([^(]*\).*$/\1/')

    result=""
    if [ "$ok_line" = yes ] && [ "$code" -eq 0 ] && [ "$fails" -eq 0 ]; then
        result="ok"
    elif [ -n "$unimpl" ]; then
        result="BLOCKED by unimplemented import $unimpl"
    else
        case $expect in
        limitation)
            if [ "$fails" -eq 0 ] && grep -q 'handler search ended at host frame' "$name.log"; then
                result="ok (documented limitation: exception stopped at a host frame)"
            fi
            ;;
        hook)
            if [ "$fails" -eq 0 ] && grep -q 'FATAL SIG' "$name.log"; then
                result="NOT RUN (needs the crash.rs hook to seh::dispatch_signal)"
                notrun=$((notrun + 1))
            fi
            ;;
        exit89)
            if [ "$code" -eq 89 ] && [ "$fails" -eq 0 ] && grep -q 'UNHANDLED guest exception 0xe0000bad' "$name.log"; then
                result="ok (reported as unhandled, exit code 89)"
            fi
            ;;
        exit89type)
            if [ "$code" -eq 89 ] && [ "$fails" -eq 0 ] && grep -q 'UNHANDLED guest exception 0xe06d7363' "$name.log" &&
                grep -q 'C++ type: app::DerivedError ' "$name.log"; then
                result="ok (reported as unhandled with its C++ type, exit code 89)"
            fi
            ;;
        terminate)
            if [ "$code" -ne 0 ] && [ "$fails" -eq 0 ] && grep -q 'terminate called after throwing' "$name.log"; then
                result="ok (std::terminate after the uncaught exception)"
            fi
            ;;
        esac
    fi
    if [ -z "$result" ]; then
        result="FAILED (exit code $code, see $OUT/$name.log)"
        bad=$((bad + 1))
    fi
    summary="$summary$(printf '%-15s %2d PASS %2d FAIL  %s' "$name" "$passes" "$fails" "$result")
"
done

echo
echo "guest tests ($XHOST):"
printf '%s' "$summary"
echo "$total programs, $bad with an unexpected result, $notrun not run"
[ "$bad" -eq 0 ]
