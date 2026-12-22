#!/bin/bash
# Install or update the personal Lode bundle that
# scripts/release-lode-personal.py published. Uses stock macOS tools only.
#
#   install.sh                 install the published release and the model
#   install.sh ARCHIVE         install another release archive (HTTPS URL or absolute path)
#   install.sh --rollback      switch back to the previously installed release
set -eu

if [[ "$(uname -s)" != Darwin || "$(uname -m)" != arm64 ]]; then
    echo "This Lode bundle requires Apple Silicon macOS." >&2
    exit 1
fi

model_url='@LODE_MODEL_URL@'
archive='@LODE_ARCHIVE_URL@'
rollback=0
case "${1:-}" in
    --rollback) rollback=1 ;;
    -*) echo "Usage: install.sh [ARCHIVE | --rollback]" >&2; exit 1 ;;
    ?*) archive=$1 ;;
esac

install_dir="$HOME/.local/lib/lode-personal"
bin_dir="$HOME/.local/bin"
config="${XDG_CONFIG_HOME:-$HOME/.config}/lode/config.json"
alias=qwen4-35b-a3b-rco-gsq-iq3-xxs
library="$HOME/.lode/models/$alias"
record="$library/.installed-files.tsv"
manifest_key=experts/manifest.json

# The model folder is written into JSON files and sed replacements unescaped.
case "$library" in
    *[\"\\\&\|]*) echo "Cannot use $library as the model folder." >&2; exit 1 ;;
esac

die() {
    echo "$1" >&2
    exit 1
}

fetch() {
    case "$1" in
        https://*) /usr/bin/curl --fail --silent --show-error --location --proto '=https' \
            --proto-redir '=https' --retry 2 --output "$2" "$1" ;;
        /*) /bin/cp "$1" "$2" ;;
        *) die "Expected an HTTPS URL or an absolute path: $1" ;;
    esac
}

sha256() {
    /usr/bin/shasum -a 256 "$1" | /usr/bin/cut -d ' ' -f 1
}

size_of() {
    if [[ -f "$1" ]]; then
        /usr/bin/stat -f %z "$1"
    else
        printf '0\n'
    fi
}

no_directory() {
    if [[ -d "$1" && ! -L "$1" ]]; then
        die "Expected a file or symlink at $1, found a directory."
    fi
}

# Record a verified file, so later updates skip hashing it again.
remember() {
    /usr/bin/awk -F '\t' -v key="$1" '$1 != key' "$record" >"$record.new"
    printf '%s\n' "$2" >>"$record.new"
    /bin/mv -f "$record.new" "$record"
}

install_model_file() {
    local key=$1 bytes=$2 digest=$3
    local line="$key"$'\t'"$bytes"$'\t'"$digest"
    local target="$library/$key"
    local partial="$target.lode-part"
    # The installed manifest differs from the published one by the model folder.
    if [[ -f "$target" ]] && /usr/bin/grep -Fxq -- "$line" "$record" &&
        [[ "$key" == "$manifest_key" || "$(size_of "$target")" == "$bytes" ]]; then
        return
    fi
    if [[ "$key" != "$manifest_key" && "$(size_of "$target")" == "$bytes" ]]; then
        echo "Checking $key"
        if [[ "$(sha256 "$target")" == "$digest" ]]; then
            remember "$key" "$line"
            return
        fi
    fi
    if [[ -L "$partial" || -d "$partial" ]]; then
        die "Cannot use $partial for a partial download."
    fi
    if [[ "$(size_of "$partial")" -gt "$bytes" ]]; then
        rm -f "$partial"
    fi
    if [[ "$(size_of "$partial")" -lt "$bytes" ]]; then
        echo "Downloading $key"
        /usr/bin/curl --fail --location --proto '=https' --proto-redir '=https' \
            --retry 2 --continue-at - --output "$partial" "$model_url/$key"
    fi
    if [[ "$(sha256 "$partial")" != "$digest" ]]; then
        rm -f "$partial"
        die "Checksum mismatch for $key. Run the installer again."
    fi
    if [[ "$key" == "$manifest_key" ]]; then
        /usr/bin/sed "s|@MODEL_DIR@|$library|g" "$partial" >"$partial.json"
        /bin/mv -f "$partial.json" "$target"
        rm -f "$partial"
    else
        /bin/mv -f "$partial" "$target"
    fi
    remember "$key" "$line"
}

install_model() {
    mkdir -p "$library/experts"
    touch "$record"
    local inventory="$library/.files.tsv.download" key bytes digest
    fetch "$model_url/files.tsv" "$inventory"
    while IFS=$'\t' read -r key bytes digest; do
        case "$key" in
            "" | /* | *..* | *[!A-Za-z0-9._/-]*) die "Unexpected model file name: $key" ;;
        esac
        [[ "$bytes" =~ ^[1-9][0-9]*$ && "$digest" =~ ^[0-9a-f]{64}$ ]] ||
            die "Invalid model inventory entry for $key. Publish the model again."
        install_model_file "$key" "$bytes" "$digest"
    done <"$inventory"
    # Files of the earlier launcher-based install.
    rm -f "$inventory" "$library/experts/moeshift-personal-manifest.json" "$library/.personal-download.lock"
}

# Move an install made before the rename from MoEShift to Lode.
migrate_moeshift() {
    local old_library="$HOME/.moeshift/models/$alias" old_install="$HOME/.local/lib/moeshift-personal" command target
    if [[ -d "$old_library" && ! -L "$old_library" && ! -e "$library" ]]; then
        mkdir -p "${library%/*}"
        /bin/mv "$old_library" "$library"
        # Its source paths name the old folder; install_model fetches it again.
        rm -f "$library/experts/manifest.json"
        rmdir "$HOME/.moeshift/models" "$HOME/.moeshift" 2>/dev/null || true
        echo "Moved the model to $library"
    fi
    for command in moeshift moeshift-agent; do
        target="$bin_dir/$command"
        # Symlinks into the old install, or copies of the old launcher.
        if { [[ -L "$target" && "$(/usr/bin/readlink "$target")" == "$old_install"/* ]]; } ||
            { [[ -f "$target" && ! -L "$target" ]] && /usr/bin/grep -q moeshift-personal "$target"; }; then
            rm -f "$target"
            echo "Removed the old $target command"
        fi
    done
    if [[ -d "$old_install" && ! -L "$old_install" ]]; then
        rm -rf -- "$old_install"
    fi
    if [[ -f "${XDG_CONFIG_HOME:-$HOME/.config}/moeshift/config.json" ]]; then
        echo "The old configuration in ${XDG_CONFIG_HOME:-$HOME/.config}/moeshift is no longer used."
    fi
}

version_of() {
    /usr/bin/sed -n 's/^version //p' "$1/release.txt" 2>/dev/null || true
}

# Point the configuration, the current release and the commands at $1.
activate() {
    local release=$1 previous=
    if [[ -L "$install_dir/current" ]]; then
        previous=$(/usr/bin/readlink "$install_dir/current")
    fi
    /usr/bin/grep -q '@MODEL_DIR@' "$release/config.json" ||
        die "$release predates this installer. Install a release archive instead."
    config_stage=$(mktemp "${config%/*}/.config.XXXXXXXX")
    /usr/bin/sed "s|@MODEL_DIR@|$library|g" "$release/config.json" >"$config_stage"
    /bin/mv -f "$config_stage" "$config"
    config_stage=
    ln -sfh "$release" "$release.link"
    # macOS mv -h replaces the symlink itself instead of moving into its target.
    /bin/mv -fh "$release.link" "$install_dir/current"
    activated=1
    if [[ -n "$previous" && "$previous" != "$release" && -d "$previous" ]]; then
        ln -sfh "$previous" "$release.previous"
        /bin/mv -fh "$release.previous" "$install_dir/previous"
    fi
    # The agent starts the lode-server binary next to its own resolved path.
    for command in lode-server lode; do
        ln -sfh "$install_dir/current/bin/$command" "$bin_dir/.$command.link"
        /bin/mv -fh "$bin_dir/.$command.link" "$bin_dir/$command"
    done
    local old_version="" new_version
    if [[ -n "$previous" ]]; then
        old_version=$(version_of "$previous")
    fi
    new_version=$(version_of "$release")
    printf 'Installed Lode %s%s\n' "$new_version" "${old_version:+ (was $old_version)}"
}

# Keep the current and previous releases.
prune() {
    local current previous= release
    current=$(/usr/bin/readlink "$install_dir/current")
    if [[ -L "$install_dir/previous" ]]; then
        previous=$(/usr/bin/readlink "$install_dir/previous")
    fi
    for release in "$install_dir"/release.*; do
        if [[ -d "$release" && ! -L "$release" && "$release" != "$current" && "$release" != "$previous" ]]; then
            rm -rf -- "$release"
        fi
    done
}

mkdir -p "$install_dir" "$bin_dir" "${config%/*}"
for destination in "$config" "$install_dir/current" "$install_dir/previous" "$bin_dir/lode-server" "$bin_dir/lode"; do
    no_directory "$destination"
done
stage=
config_stage=
activated=0
cleanup() {
    if [[ -n "$config_stage" ]]; then
        rm -f -- "$config_stage"
    fi
    if [[ -n "$stage" && "$activated" == 0 ]]; then
        rm -rf -- "$stage"
    fi
}
trap cleanup EXIT

if [[ "$rollback" == 1 ]]; then
    [[ -L "$install_dir/previous" && -d "$install_dir/previous" ]] || die "No previous release to roll back to."
    activate "$(/usr/bin/readlink "$install_dir/previous")"
else
    migrate_moeshift
    install_model
    stage=$(mktemp -d "$install_dir/release.XXXXXXXX")
    echo "Downloading ${archive##*/}"
    fetch "$archive" "$stage/bundle.tar.gz"
    fetch "$archive.sha256" "$stage/bundle.sha256"
    [[ "$(sha256 "$stage/bundle.tar.gz")" == "$(/usr/bin/cut -d ' ' -f 1 "$stage/bundle.sha256")" ]] ||
        die "Checksum mismatch for ${archive##*/}. Run the installer again."
    /usr/bin/tar -xzf "$stage/bundle.tar.gz" -C "$stage"
    rm "$stage/bundle.tar.gz" "$stage/bundle.sha256"
    "$stage/bin/lode-server" --version >/dev/null
    "$stage/bin/lode" --help >/dev/null
    activate "$stage"
fi
prune

case ":$PATH:" in
    *":$bin_dir:"*) ;;
    *)
        if [[ "${SHELL:-}" == */zsh ]]; then
            line='export PATH="$HOME/.local/bin:$PATH"'
            if ! /usr/bin/grep -Fqx -- "$line" "$HOME/.zprofile" 2>/dev/null; then
                printf '\n%s\n' "$line" >>"$HOME/.zprofile"
                echo "Added ~/.local/bin to PATH in ~/.zprofile."
            fi
            echo "Open a new terminal to run lode by name."
        else
            echo "Add $bin_dir to PATH to run lode by name."
        fi
        ;;
esac
if /usr/bin/pgrep -x lode-server >/dev/null; then
    echo "A lode-server process is still running the old version. Stop it with: pkill -x lode-server"
fi
echo "Configuration: $config"
