#!/bin/bash
set -eu

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "This MoEShift bundle requires Apple Silicon macOS." >&2
    exit 1
fi

archive_url="${1:-@MOESHIFT_ARCHIVE_URL@}"
install_dir="$HOME/.local/lib/moeshift-personal"
bin_dir="$HOME/.local/bin"
config="${XDG_CONFIG_HOME:-$HOME/.config}/moeshift/config.json"
alias=qwen4-35b-a3b-rco-gsq-iq3-xxs
library="$HOME/.moeshift/models/$alias"
mkdir -p "$install_dir" "$bin_dir"
stage=$(mktemp -d "$install_dir/release.XXXXXXXX")
config_stage=
activated=0
cleanup() {
    if [[ -n "$config_stage" ]]; then
        rm -f -- "$config_stage"
    fi
    if [[ "$activated" == 0 ]]; then
        rm -rf -- "$stage"
    fi
}
trap cleanup EXIT
case "$archive_url" in
    https://*) /usr/bin/curl -fsSL --proto '=https' --retry 2 "$archive_url" -o "$stage/bundle.tar.gz" ;;
    /*) /bin/cp "$archive_url" "$stage/bundle.tar.gz" ;;
    *) echo "Pass an HTTPS archive URL or an absolute path to a local bundle." >&2; exit 1 ;;
esac
/usr/bin/tar -xzf "$stage/bundle.tar.gz" -C "$stage"
rm "$stage/bundle.tar.gz"

"$stage/bin/moeshift" --version
"$stage/bin/moeshift-agent" --help >/dev/null
for command in moeshift moeshift-agent; do
    if [[ -d "$bin_dir/$command" && ! -L "$bin_dir/$command" ]]; then
        echo "Expected a file at $bin_dir/$command, found a directory." >&2
        exit 1
    fi
    /usr/bin/install -m 0755 "$stage/launcher.sh" "$stage/$command-launcher"
done
model=$(/usr/bin/plutil -extract "models.$alias.args.model" raw "$stage/config.json")
/usr/bin/plutil -replace "models.$alias.args.model" -string "$library/$model" "$stage/config.json"
/usr/bin/plutil -replace "models.$alias.args.moe-experts" -string "$library/experts/moeshift-personal-manifest.json" "$stage/config.json"
mkdir -p "${config%/*}"
for destination in "$config" "$install_dir/current"; do
    if [[ -d "$destination" && ! -L "$destination" ]]; then
        echo "Expected a file or symlink at $destination, found a directory." >&2
        exit 1
    fi
done
config_stage=$(mktemp "${config%/*}/.config.XXXXXXXX")
/usr/bin/plutil -convert json -o "$config_stage" "$stage/config.json"
/bin/mv -fh "$config_stage" "$config"
ln -s "$stage" "$stage/link"
# macOS mv -h replaces the current symlink itself.
/bin/mv -fh "$stage/link" "$install_dir/current"
activated=1
for command in moeshift moeshift-agent; do
    /bin/mv -fh "$stage/$command-launcher" "$bin_dir/$command"
done
printf 'Installed %s and %s\nConfiguration: %s\n' "$bin_dir/moeshift" "$bin_dir/moeshift-agent" "$config"
printf 'Run %s from your project. The first launch downloads missing model files.\n' "$bin_dir/moeshift-agent"
