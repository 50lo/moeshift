#!/bin/bash
set -eu

prefix="$1"
library="$2"
base=$(cat "$prefix/model-url")
size_of() {
    if [[ -f "$1" ]]; then
        /usr/bin/stat -L -f %z "$1"
    else
        printf '0\n'
    fi
}

while IFS=$'\t' read -r key bytes; do
    target="$library/$key"
    if [[ "$key" == experts/manifest.json ]]; then
        # Preserve the standard local manifest created by the setup wizard.
        target="$library/experts/moeshift-personal-manifest.json"
    fi
    if [[ "$(size_of "$target")" == "$bytes" ]]; then
        continue
    fi
    partial="$target.moeshift-part"
    if [[ -L "$partial" || -d "$partial" ]]; then
        echo "Cannot use $partial for a partial download." >&2
        exit 1
    fi
    if [[ "$(size_of "$partial")" -gt "$bytes" ]]; then
        rm -f "$partial"
    fi
    if [[ "$(size_of "$partial")" != "$bytes" ]]; then
        echo "Downloading $key"
        /usr/bin/curl --fail --location --proto '=https' --proto-redir '=https' \
            --retry 2 --continue-at - --output "$partial" "$base/$key"
    fi
    if [[ "$(size_of "$partial")" != "$bytes" ]]; then
        echo "Unexpected size for $key. Expected $bytes bytes. Run again to retry." >&2
        exit 1
    fi
    /bin/mv -fh "$partial" "$target"
done <"$prefix/model-files.tsv"
