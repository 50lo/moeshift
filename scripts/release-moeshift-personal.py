#!/usr/bin/env python3
"""Build the personal Apple Silicon bundle, and publish it when requested."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
from urllib.error import HTTPError
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
ALIAS = "qwen4-35b-a3b-rco-gsq-iq3-xxs"
MODEL_PREFIX = "models/qwen4-35b-a3b-iq3-xxs-packed-v1"
# install.sh replaces this with the destination's model folder in the
# configuration and the expert manifest.
MODEL_DIR = "@MODEL_DIR@"
SHARDS = tuple(f"Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-{i:05d}-of-00002.gguf" for i in (1, 2))
MODEL_KEYS = {*SHARDS, "experts/manifest.json", *(f"experts/layer_{i:03d}.bin" for i in range(41))}


def run(*args, **kwargs):
    subprocess.run(args, check=True, **kwargs)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while chunk := source.read(1 << 24):
            digest.update(chunk)
    return digest.hexdigest()


def git(*args):
    return subprocess.run(("git", "-C", ROOT, *args), check=True, capture_output=True, text=True).stdout.strip()


def bundle_config(path):
    config = json.loads(path.read_text())
    profile = config["models"][ALIAS]
    if "mmproj" in profile["args"]:
        raise ValueError("The personal bundle does not publish a vision projector. Remove args.mmproj.")
    profile["args"]["model"] = f"{MODEL_DIR}/{SHARDS[0]}"
    profile["args"]["moe-experts"] = f"{MODEL_DIR}/experts"
    config["models"] = {ALIAS: profile}
    return json.dumps(config, indent=2) + "\n"


def build(args, bundle):
    run("cmake", "-S", ROOT, "-B", args.build_dir, "-DCMAKE_BUILD_TYPE=Release",
        "-DCMAKE_OSX_ARCHITECTURES=arm64", "-DBUILD_SHARED_LIBS=OFF", "-DGGML_METAL=ON",
        "-DGGML_METAL_EMBED_LIBRARY=ON", "-DGGML_NATIVE=OFF", "-DLLAMA_OPENSSL=OFF",
        "-DLLAMA_BUILD_TESTS=OFF")
    run("cmake", "--build", args.build_dir, "--target", "moeshift", "moeshift-agent", "-j", str(args.jobs))
    with tempfile.TemporaryDirectory(prefix="moeshift-install-") as prefix:
        run("cmake", "--install", args.build_dir, "--component", "moeshift", "--prefix", prefix)
        # Only the binaries ship: the configuration always comes with the
        # bundle, so the setup wizard and its Python files are not needed.
        (bundle / "bin").mkdir(parents=True)
        for command in ("moeshift", "moeshift-agent"):
            shutil.copy2(Path(prefix) / "bin" / command, bundle / "bin" / command)
    (bundle / "config.json").write_text(bundle_config(args.config))
    run(bundle / "bin/moeshift-agent", "--help", stdout=subprocess.DEVNULL)
    output = subprocess.run((bundle / "bin/moeshift", "--version"), check=True, capture_output=True, text=True).stdout
    version = output.strip().removeprefix("MoEShift ")
    built = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    (bundle / "release.txt").write_text(f"version {version}\ncommit {git('rev-parse', 'HEAD')}\nbuilt {built}\n")
    return version


def s3_settings(args):
    keys = {"S3_URL", "S3_REGION", "S3_KEY_ID", "S3_ACCESS_KEY"}
    settings = {}
    for line in args.env_file.read_text().splitlines():
        assignment = re.match(r"^\s*(?:export\s+)?([A-Za-z_]\w*)\s*=\s*(.*)$", line)
        if assignment and assignment[1] in keys:
            values = shlex.split(assignment[2], comments=True)
            if len(values) != 1 or not values[0]:
                raise ValueError(f"Expected one value for {assignment[1]} in the release environment file.")
            settings[assignment[1]] = values[0]
    if keys - settings.keys():
        raise ValueError(f"Missing release variables: {', '.join(sorted(keys - settings.keys()))}")
    endpoint = settings["S3_URL"].rstrip("/")
    url = urlsplit(endpoint)
    if (url.scheme != "https" or not re.fullmatch(r"[A-Za-z0-9.-]+(?::[0-9]+)?", url.netloc)
            or url.path or url.query or url.fragment or not re.fullmatch(r"[A-Za-z0-9.-]+", args.bucket)):
        raise ValueError("Expected an HTTPS S3 endpoint and a DNS-style bucket name.")

    public_bucket = f"{endpoint}/{args.bucket}"
    env = {key: value for key, value in os.environ.items() if not key.startswith("AWS_")}
    env.update(AWS_ACCESS_KEY_ID=settings["S3_KEY_ID"], AWS_SECRET_ACCESS_KEY=settings["S3_ACCESS_KEY"],
               AWS_CONFIG_FILE=os.devnull, AWS_SHARED_CREDENTIALS_FILE=os.devnull, AWS_EC2_METADATA_DISABLED="true")
    aws = ("aws", "--endpoint-url", endpoint, "--region", settings["S3_REGION"],
           "--cli-read-timeout", "600", "s3", "cp")
    return public_bucket, aws, env


def upload(args, s3, path, key, *options):
    _, aws, env = s3
    # VersityGW stores per-part metadata in an xattr. Keep the two GGUF shards
    # below 160 parts so that metadata fits on the homelab's ext4 volume.
    with tempfile.NamedTemporaryFile(mode="w") as config:
        config.write("[default]\ns3 =\n    multipart_chunksize = 256MB\n")
        config.flush()
        run(*aws, path, f"s3://{args.bucket}/{key}", "--only-show-errors", *options,
            env={**env, "AWS_CONFIG_FILE": config.name})


def check_index(index):
    entries = {}
    for line in index.splitlines():
        fields = line.split("\t")
        if (len(fields) != 3 or fields[0] in entries or not re.fullmatch(r"[1-9][0-9]{0,11}", fields[1])
                or not re.fullmatch(r"[0-9a-f]{64}", fields[2])):
            raise ValueError("Invalid model inventory entry. Publish the model again with --publish-model.")
        entries[fields[0]] = int(fields[1])
    if entries.keys() != MODEL_KEYS:
        raise ValueError("Unexpected objects in the Qwen4 model inventory.")
    return index.rstrip("\n") + "\n"


def model_files(directory, staging):
    manifest = json.loads((directory / "experts/manifest.json").read_text())
    layers = {entry["repacked_file"] for entry in manifest["entries"]}
    packed = {f"experts/{layer}" for layer in layers}
    if {*SHARDS, "experts/manifest.json", *packed} != MODEL_KEYS:
        raise ValueError("Expert layer files do not match the maintained Qwen4 model.")
    # The runtime resolves repacked_file relative to the manifest. The setup
    # wizard compares these source paths with the GGUF paths, so install.sh
    # writes the destination's model folder in place of the placeholder.
    manifest["source"]["model_files"] = [f"{MODEL_DIR}/{shard}" for shard in SHARDS]
    for entry in manifest["entries"]:
        entry["source_shard"] = f"{MODEL_DIR}/{SHARDS[entry['source_shard_index']]}"
    portable = staging / "manifest.json"
    portable.write_text(json.dumps(manifest, indent=2) + "\n")
    return {**{key: directory / key for key in (*SHARDS, *sorted(packed))},
            "experts/manifest.json": portable}


def public_size(url):
    with urlopen(Request(url, method="HEAD"), timeout=30) as response:
        return int(response.headers["Content-Length"])


def publish_model(args, s3, model_url, staging):
    # Only the release Mac needs the expert tooling and its Python packages.
    sys.path.insert(0, str(ROOT / "tools/moe"))
    import onboarding
    directory = args.model_dir.resolve()
    preset = next(preset for preset in onboarding.PRESETS if preset.alias == ALIAS)
    for i, name in enumerate(SHARDS):
        onboarding.validate_shard(directory / name, preset, i)
    onboarding.verify(preset, directory / SHARDS[0], directory / "experts")
    files = model_files(directory, staging)
    lines = []
    for key, path in files.items():
        print(f"Hashing {key}", flush=True)
        lines.append(f"{key}\t{path.stat().st_size}\t{sha256(path)}\n")
    index = staging / "files.tsv"
    index.write_text(check_index("".join(lines)))
    for key, path in files.items():
        upload(args, s3, path, f"{MODEL_PREFIX}/{key}")
        try:
            size = public_size(f"{model_url}/{key}")
        except HTTPError as error:
            raise ValueError(f"Upload command succeeded for {key}, but its anonymous HEAD returned HTTP {error.code}.") from error
        if size != path.stat().st_size:
            raise ValueError(f"Published object has unexpected size: {key}")
    upload(args, s3, index, f"{MODEL_PREFIX}/files.tsv", "--content-type", "text/tab-separated-values",
           "--cache-control", "no-cache")
    print(f"Model inventory: {model_url}/files.tsv", flush=True)


def publish(args, s3, archive, checksum, installer):
    public_bucket, _, _ = s3
    archive_url = f"{public_bucket}/releases/{archive.name}"
    upload(args, s3, archive, f"releases/{archive.name}")
    upload(args, s3, checksum, f"releases/{checksum.name}", "--content-type", "text/plain")
    # Publish the new entry point only after anonymous readers can reach its payload.
    for url in (archive_url, f"{archive_url}.sha256"):
        run("curl", "-fsSIL", "--proto", "=https", url, stdout=subprocess.DEVNULL)
    upload(args, s3, installer, "install.sh", "--content-type", "text/x-shellscript", "--cache-control", "no-cache")
    installer_url = f"{public_bucket}/install.sh"
    run("curl", "-fsSIL", "--proto", "=https", installer_url, stdout=subprocess.DEVNULL)
    print(f"Installer: {installer_url}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=ROOT / "build/personal-native")
    parser.add_argument("--output", type=Path, default=ROOT / "build/personal-release")
    parser.add_argument("--jobs", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--upload", action="store_true", help="Publish the small app archive and installer.")
    mode.add_argument("--publish-model", action="store_true", help="Publish the existing GGUF and packed expert files only.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/moeshift.json",
                        help="Configuration to ship. Its model and expert paths are replaced.")
    parser.add_argument("--model-dir", type=Path, default=Path.home() / ".moeshift/models" / ALIAS)
    parser.add_argument("--env-file", type=Path, default=ROOT / ".env")
    parser.add_argument("--bucket", default="moeshift-agent")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("This release targets Apple Silicon macOS.")
    s3 = s3_settings(args)
    model_url = f"{s3[0]}/{MODEL_PREFIX}"
    if args.publish_model:
        with tempfile.TemporaryDirectory(prefix="moeshift-model-release-") as tmp:
            publish_model(args, s3, model_url, Path(tmp))
        return
    if args.upload and git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Commit or stash tracked changes before publishing, so the release matches a commit.")
    # The installer downloads this inventory, so refuse a release it cannot install.
    with urlopen(f"{model_url}/files.tsv", timeout=30) as response:
        check_index(response.read(16384).decode())
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="moeshift-package-") as tmp:
        bundle = Path(tmp) / "bundle"
        version = build(args, bundle)
        # '+' in an S3 key is easily read back as a space.
        archive = args.output / f"moeshift-{version.replace('+', '-')}-darwin-arm64.tar.gz"
        staged_archive = Path(tmp) / archive.name
        run("tar", "-czf", staged_archive, "-C", bundle, ".")
        shutil.move(staged_archive, archive)
    checksum = archive.with_name(archive.name + ".sha256")
    checksum.write_text(sha256(archive) + "\n")
    archive_url = f"{s3[0]}/releases/{archive.name}" if args.upload else str(archive.resolve())
    installer = args.output / "install.sh"
    installer.write_text((SCRIPTS / "install-moeshift-personal.sh").read_text()
                         .replace("@MOESHIFT_MODEL_URL@", model_url)
                         .replace("@MOESHIFT_ARCHIVE_URL@", archive_url))
    print(f"Bundle: {archive} ({version})", flush=True)
    if args.upload:
        publish(args, s3, archive, checksum, installer)
    else:
        print(f"Install locally: /bin/bash {shlex.quote(str(installer))}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Release failed: {error}")
