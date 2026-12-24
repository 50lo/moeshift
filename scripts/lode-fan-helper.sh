#!/bin/sh
set -eu

PATH=/usr/bin:/bin:/usr/sbin:/sbin
LC_ALL=C
export PATH LC_ALL

label=dev.50lo.lode-fan-helper
job=system/$label
helper_dir=/Library/PrivilegedHelperTools
helper=$helper_dir/$label
plist=/Library/LaunchDaemons/$label.plist
log=/var/log/$label.log
socket=/var/run/lode-fan-boost.sock

die() {
    echo "$*" >&2
    exit 1
}

usage() {
    die "Usage: $0 install [built-helper-path] | status | uninstall"
}

job_pid() {
    awk '$1 == "pid" && $2 == "=" { print $3; exit }'
}

show_status() {
    if [ ! -f "$plist" ] || [ ! -x "$helper" ]; then
        if [ -e "$plist" ] || [ -e "$helper" ]; then
            echo "Fan helper installation is incomplete."
        else
            echo "Fan helper is not installed."
        fi
        return
    fi
    uid=$(plutil -extract ProgramArguments.2 raw -o - "$plist")
    echo "Fan helper installed for UID $uid."
    if state=$(launchctl print "$job" 2>/dev/null); then
        pid=$(printf '%s\n' "$state" | job_pid)
        if [ -n "$pid" ]; then
            echo "launchd helper running (PID $pid)."
            if [ -S "$socket" ]; then
                echo "Local fan socket is present."
            fi
        else
            echo "launchd job loaded, waiting for the helper process."
        fi
    else
        echo "launchd job not loaded."
    fi
    "$helper" --status
}

[ "$(uname -s)" = Darwin ] || die "The fan helper requires macOS."

action=${1:-}
case "$action" in
    status) [ "$#" -eq 1 ] || usage; show_status; exit ;;
    install) [ "$#" -le 2 ] || usage ;;
    uninstall) [ "$#" -eq 1 ] || usage ;;
    *) usage ;;
esac

script_dir=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)
if [ "$(id -u)" -ne 0 ]; then
    exec sudo /bin/sh "$script_dir/${0##*/}" "$@"
fi

# Serialize installation and removal independently of the running helper.
umask 077
exec 9>>"/var/run/$label.install.lock"
lockf -t 20 9 || die "Another fan helper setup operation is running."

if [ "$action" = uninstall ]; then
    if [ ! -e "$plist" ] && [ ! -e "$helper" ] && ! launchctl print "$job" >/dev/null 2>&1; then
        echo "Fan helper is not installed."
        exit 0
    fi
    [ -x "$helper" ] || die "Cannot verify automatic fans without $helper."
    was_loaded=false
    if launchctl print "$job" >/dev/null 2>&1; then
        launchctl bootout "$job"
        was_loaded=true
    fi
    # A forced stop can leave modes pending. Reuse startup recovery under the
    # helper lock, then verify every fan before deleting the installed files.
    if ! "$helper" --restore; then
        if [ "$was_loaded" = true ]; then
            launchctl bootstrap system "$plist" || true
        fi
        die "Automatic fan control could not be verified. Installation retained."
    fi
    for attempt in 1 2 3 4 5; do
        if ! launchctl print "$job" >/dev/null 2>&1; then
            rm -f "$plist" "$helper" "$log"
            echo "Fan helper uninstalled."
            exit 0
        fi
        sleep 1
    done
    die "The launchd job is still loaded. Installation retained."
fi

uid=${SUDO_UID:-}
case "$uid" in
    ''|*[!0-9]*) die "Run install from the macOS account that runs lode-server." ;;
esac
[ "$uid" -gt 0 ] && id -nu "$uid" >/dev/null || die "Invalid local user UID: $uid"
source=${2:-$script_dir/../build/bin/lode-fan-helper}
[ -x "$source" ] || die "Build the helper first with cmake --build build --target lode-fan-helper."
"$source" --status >/dev/null

stage=$(mktemp -d /private/tmp/lode-fan-helper.XXXXXX)
trap 'rm -rf "$stage"' EXIT
cat > "$stage/job.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>$label</string>
    <key>ProgramArguments</key>
    <array>
        <string>$helper</string>
        <string>--launchd</string>
        <string>$uid</string>
    </array>
    <key>KeepAlive</key>
    <true/>
    <key>ThrottleInterval</key>
    <integer>2</integer>
    <key>ExitTimeOut</key>
    <integer>15</integer>
    <key>StandardErrorPath</key>
    <string>$log</string>
</dict>
</plist>
EOF
plutil -lint -s "$stage/job.plist"

if { [ -e "$helper" ] && ! cmp -s "$source" "$helper"; } ||
   { [ -e "$plist" ] && ! cmp -s "$stage/job.plist" "$plist"; }; then
    die "A different fan helper is installed. Run uninstall before installing this build."
fi
if ! launchctl print "$job" >/dev/null 2>&1; then
    # Recover a stale foreground session, or refuse an existing live helper.
    "$source" --restore >/dev/null || die "Could not prepare the fans for installation."
fi
[ -d "$helper_dir" ] || install -d -o root -g wheel -m 755 "$helper_dir"
if [ ! -e "$helper" ]; then
    install -o root -g wheel -m 755 "$source" "$stage/helper"
    mv "$stage/helper" "$helper"
fi
if [ ! -e "$plist" ]; then
    chown root:wheel "$stage/job.plist"
    chmod 644 "$stage/job.plist"
    mv "$stage/job.plist" "$plist"
fi
if ! launchctl print "$job" >/dev/null 2>&1; then
    launchctl bootstrap system "$plist"
fi
for attempt in 1 2 3 4 5 6 7 8 9 10; do
    if [ -S "$socket" ] && [ -n "$(launchctl print "$job" 2>/dev/null | job_pid)" ]; then
        show_status
        exit 0
    fi
    sleep 1
done
show_status
die "The launchd fan helper did not become ready. See $log."
