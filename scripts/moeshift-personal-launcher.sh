#!/bin/bash
set -eu

prefix=$(cd "$HOME/.local/lib/moeshift-personal/current" && pwd -P)
binary="$prefix/bin/${0##*/}"
config="${XDG_CONFIG_HOME:-$HOME/.config}/moeshift/config.json"

explicit_config=0
read_config=0
for arg in "$@"; do
    if [[ "$read_config" == 1 ]]; then
        config="$arg"
        explicit_config=1
        read_config=0
        continue
    fi
    case "$arg" in
        --help|-h|--version|--worker|--moe-experts) exec "$binary" "$@" ;;
        --config) read_config=1 ;;
        --model)
            if [[ "${0##*/}" == moeshift ]]; then exec "$binary" "$@"; fi
            ;;
    esac
done
if [[ "$read_config" == 1 || ( "$explicit_config" == 0 && "${0##*/}" == moeshift && -e moeshift.json ) ]]; then
    exec "$binary" "$@"
fi
if [[ -f "$config" ]]; then
    alias=qwen4-35b-a3b-rco-gsq-iq3-xxs
    library="$HOME/.moeshift/models/$alias"
    expected_model=$(/usr/bin/plutil -extract "models.$alias.args.model" raw "$prefix/config.json")
    model=$(/usr/bin/plutil -extract "models.$alias.args.model" raw "$config" 2>/dev/null || true)
    experts=$(/usr/bin/plutil -extract "models.$alias.args.moe-experts" raw "$config" 2>/dev/null || true)
    if [[ "$model" == "$library/$expected_model" && "$experts" == "$library/experts/moeshift-personal-manifest.json" ]]; then
        mkdir -p "$library/experts"
        /usr/bin/lockf -k "$library/.personal-download.lock" /bin/bash "$prefix/fetch-model.sh" "$prefix" "$library" >&2
    fi
fi
exec "$binary" "$@"
