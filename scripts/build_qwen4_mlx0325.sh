#!/usr/bin/env bash
set -euo pipefail

# Opt-in Qwen4 build against the pinned MLX 0.32.5 backend. The ordinary
# workspace remains on MLX 0.31.x; all source adaptation and Cargo output live
# under target/qwen4-mlx0325.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_REQUESTED="${QWEN4_MLX0325_OUT:-$ROOT/target/qwen4-mlx0325}"

MLX_RS_REPO="https://github.com/dusterbloom/mlx-rs.git"
MLX_RS_REV="4865fc5bea262c5ebdcdfb37e7544c083b05866f"
MLX_C_REV="8d7de05d628d25c9ca6b25ae18fd021acf91e90d"
MLX_CORE_TAG="v0.32.5"
COMPAT_PATCH="$ROOT/scripts/qwen4-mlx0325-compat.patch"

run_test=0
fresh=0
prepare_only=0
for arg in "$@"; do
    case "$arg" in
        --test) run_test=1 ;;
        --fresh) fresh=1 ;;
        --prepare-only) prepare_only=1 ;;
        -h|--help)
            echo "usage: $0 [--fresh] [--prepare-only] [--test]"
            echo "  --fresh  discard only this builder's staged source and Cargo target"
            echo "  --prepare-only  validate and patch staging without compiling"
            echo "  --test   run the ignored full-checkpoint parity test after the build"
            exit 0
            ;;
        *) echo "unknown argument: $arg" >&2; exit 2 ;;
    esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "Qwen4 MLX 0.32.5 build requires macOS" >&2
    exit 1
fi
for command in cargo git patch python3 rsync shasum; do
    command -v "$command" >/dev/null || {
        echo "missing required command: $command" >&2
        exit 1
    }
done

# Resolve symlinks before any recursive operation. Keeping every mutable build
# path below this repository's target/ directory prevents a custom OUT from
# becoming part of its own staged source tree or targeting unrelated data.
OUT="$(python3 - "$OUT_REQUESTED" <<'PY'
from pathlib import Path
import sys

print(Path(sys.argv[1]).expanduser().resolve())
PY
)"
case "$OUT" in
    "$ROOT/target/"*) ;;
    *)
        echo "QWEN4_MLX0325_OUT must resolve below $ROOT/target" >&2
        exit 1
        ;;
esac

WORK="$OUT/.work"
STAGE="$WORK/workspace"
MLX_RS="$WORK/mlx-rs"
MLX_C="$MLX_RS/mlx-sys/src/mlx-c"
CARGO_TARGET="$OUT/cargo-target"
LOCK_DIR="$OUT/.builder-lock"
GPU_LOCK="${QWEN4_MLX0325_GPU_LOCK:-$OUT/device.lock}"

mkdir -p "$OUT"
if ! mkdir "$LOCK_DIR" 2>/dev/null; then
    echo "another Qwen4 MLX 0.32.5 builder owns $LOCK_DIR" >&2
    exit 1
fi
printf '%s\n' "$$" > "$LOCK_DIR/pid"
cleanup_lock() {
    rm -f "$LOCK_DIR/pid"
    rmdir "$LOCK_DIR" 2>/dev/null || true
}
trap cleanup_lock EXIT INT TERM

mkdir -p "$WORK"
if [[ "$fresh" == 1 ]]; then
    rm -rf "$STAGE" "$MLX_RS" "$CARGO_TARGET"
fi

# Snapshot exactly the Cargo workspace inputs without touching its worktree.
# This carries deliberate uncommitted feature work, fixtures, and Metal sources
# while excluding every cache, model download, and output directory.
rm -rf "$STAGE"
mkdir -p "$STAGE"
rsync -a "$ROOT/Cargo.toml" "$ROOT/Cargo.lock" "$STAGE/"
mkdir -p "$STAGE/.cargo"
rsync -a "$ROOT/.cargo/config.toml" "$STAGE/.cargo/config.toml"
rsync -a --delete "$ROOT/crates/" "$STAGE/crates/"

if [[ ! -d "$MLX_RS/.git" ]]; then
    git clone --no-checkout "$MLX_RS_REPO" "$MLX_RS"
fi
if [[ "$(git -C "$MLX_RS" remote get-url origin)" != "$MLX_RS_REPO" ]]; then
    echo "unexpected mlx-rs origin in $MLX_RS" >&2
    exit 1
fi
if ! git -C "$MLX_RS" cat-file -e "$MLX_RS_REV^{commit}" 2>/dev/null; then
    git -C "$MLX_RS" fetch --no-tags origin "$MLX_RS_REV"
fi
git -C "$MLX_RS" checkout --detach "$MLX_RS_REV"
git -C "$MLX_RS" reset --hard "$MLX_RS_REV"
git -C "$MLX_RS" submodule sync --recursive
git -C "$MLX_RS" submodule update --init --recursive
if ! git -C "$MLX_C" cat-file -e "$MLX_C_REV^{commit}" 2>/dev/null; then
    git -C "$MLX_C" fetch --no-tags origin "$MLX_C_REV"
fi
git -C "$MLX_C" reset --hard "$MLX_C_REV"

python3 - "$STAGE" "$MLX_RS" <<'PY'
from pathlib import Path
import sys

stage, mlx_rs = map(Path, sys.argv[1:])
mlx_c = mlx_rs / "mlx-sys/src/mlx-c"


def replace(path: Path, old: str, new: str, expected: int = 1) -> None:
    text = path.read_text()
    count = text.count(old)
    if count != expected:
        raise SystemExit(f"{path}: expected {expected} exact matches, found {count}")
    path.write_text(text.replace(old, new))


# Pin the native core and adapt the MLX-C 0.32.2 wrapper to 0.32.5's two API
# additions. These are the only MLX-C source changes.
replace(mlx_c / "CMakeLists.txt", "GIT_TAG v0.32.2)", "GIT_TAG v0.32.5)")
replace(
    mlx_c / "mlx/c/fast.cpp",
    """            mlx_array_get_(values),
            scale,
            std::string(mask_mode),""",
    """            mlx_array_get_(values),
            scale,
            -1,
            std::string(mask_mode),""",
)
replace(
    mlx_c / "mlx/c/ops.cpp",
    """            std::string(mode),
            sorted_indices,""",
    """            std::string(mode),
            std::nullopt,
            sorted_indices,""",
)

# MLX 0.32.5 reads GPU metadata through IORegistry when statically linked.
replace(
    mlx_rs / "mlx-sys/build.rs",
    '        println!("cargo:rustc-link-lib=framework=Metal");\n',
    '        println!("cargo:rustc-link-lib=framework=Metal");\n'
    '        // MLX 0.32.5 queries the IORegistry for GPU core metadata.\n'
    '        println!("cargo:rustc-link-lib=framework=IOKit");\n',
)

# Use the local immutable fork only inside the staged workspace.
replace(
    stage / "Cargo.toml",
    'mlx-rs = { git = "https://github.com/dusterbloom/mlx-rs.git", branch = "mlx-0.31" }\n'
    'mlx-sys = { git = "https://github.com/dusterbloom/mlx-rs.git", branch = "mlx-0.31" }',
    'mlx-rs = { path = "../mlx-rs/mlx-rs" }\n'
    'mlx-sys = { path = "../mlx-rs/mlx-sys" }',
)

# Path dependencies have no registry/git source. Keep the staged lockfile
# exact so both the server and checkpoint test can resolve with --locked.
lock = stage / "Cargo.lock"
replace(
    lock,
    'source = "git+https://github.com/dusterbloom/mlx-rs.git?branch=mlx-0.31#b46423d2447d3db354c134a0ef25ff55dfdfe8b6"\n',
    "",
    expected=4,
)
replace(
    lock,
    ' "mlx-rs",\n "nix 0.31.3",',
    ' "mlx-rs",\n "mlx-sys",\n "nix 0.31.3",',
)
PY

# Apply the compatibility delta that was used by the measured static 0.32.5
# server. Exact context and zero fuzz make source drift a hard failure.
patch --batch --forward --fuzz=0 -d "$STAGE" -p1 < "$COMPAT_PATCH"

if [[ "$prepare_only" == 1 ]]; then
    echo "Prepared Qwen4 MLX 0.32.5 staging:"
    echo "  workspace: $STAGE"
    echo "  mlx-rs:    $MLX_RS ($MLX_RS_REV)"
    echo "  mlx-c:     $MLX_C ($MLX_C_REV; core $MLX_CORE_TAG)"
    echo "  cargo out: $CARGO_TARGET"
    exit 0
fi

export CARGO_TARGET_DIR="$CARGO_TARGET"
export CMAKE_BUILD_PARALLEL_LEVEL="${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
cargo build --locked --manifest-path "$STAGE/Cargo.toml" -p higgs --release

# Cargo can retain more than one mlx-sys feature fingerprint after `--test`.
# Accept only candidates whose own CMake checkout is the pinned native tag,
# and require every such metallib to be byte-identical.
metallib_list="$WORK/metallibs-v0325.txt"
: > "$metallib_list"
while IFS= read -r candidate; do
    candidate_source="${candidate%/lib/mlx.metallib}/_deps/mlx-src"
    candidate_tag="$(git -C "$candidate_source" describe --tags --exact-match 2>/dev/null || true)"
    if [[ "$candidate_tag" == "$MLX_CORE_TAG" ]]; then
        printf '%s\n' "$candidate" >> "$metallib_list"
    fi
done < <(find "$CARGO_TARGET/release/build" -path '*/mlx-sys-*/out/build/lib/mlx.metallib' -type f -print)

count="$(wc -l < "$metallib_list" | tr -d ' ')"
if [[ "$count" == 0 ]]; then
    echo "no isolated $MLX_CORE_TAG mlx.metallib found" >&2
    exit 1
fi
metallib_hashes="$(while IFS= read -r candidate; do shasum -a 256 "$candidate"; done < "$metallib_list" | awk '{print $1}' | sort -u)"
hash_count="$(printf '%s\n' "$metallib_hashes" | sed '/^$/d' | wc -l | tr -d ' ')"
if [[ "$hash_count" != 1 ]]; then
    echo "isolated $MLX_CORE_TAG metallibs are not byte-identical" >&2
    printf '%s\n' "$metallib_hashes" >&2
    exit 1
fi
native_metallib="$(sed -n '1p' "$metallib_list")"

binary_tmp="$OUT/.higgs.$$"
metallib_tmp="$OUT/.mlx.metallib.$$"
cp "$CARGO_TARGET/release/higgs" "$binary_tmp"
chmod 755 "$binary_tmp"
cp "$native_metallib" "$metallib_tmp"
mv "$binary_tmp" "$OUT/higgs"
mv "$metallib_tmp" "$OUT/mlx.metallib"

repo_rev="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
repo_dirty="$(git -C "$ROOT" status --porcelain 2>/dev/null | shasum -a 256 | awk '{print $1}')"
stage_tree_sha="$(python3 - "$STAGE" <<'PY'
from hashlib import sha256
from pathlib import Path
import os
import sys

root = Path(sys.argv[1])
digest = sha256()
for path in sorted(root.rglob("*")):
    relative = path.relative_to(root).as_posix().encode()
    if path.is_symlink():
        kind = b"L"
        content = os.readlink(path).encode()
        mode = 0
    elif path.is_file():
        kind = b"F"
        content = path.read_bytes()
        mode = path.stat().st_mode & 0o777
    else:
        continue
    digest.update(kind + b"\0" + relative + b"\0" + f"{mode:o}".encode() + b"\0")
    digest.update(len(content).to_bytes(8, "big") + content)
print(digest.hexdigest())
PY
)"
cargo_lock_sha="$(shasum -a 256 "$STAGE/Cargo.lock" | awk '{print $1}')"
builder_sha="$(shasum -a 256 "$ROOT/scripts/build_qwen4_mlx0325.sh" | awk '{print $1}')"
compat_patch_sha="$(shasum -a 256 "$COMPAT_PATCH" | awk '{print $1}')"
mlx_rs_patch_sha="$(git -C "$MLX_RS" diff --binary | shasum -a 256 | awk '{print $1}')"
mlx_c_patch_sha="$(git -C "$MLX_C" diff --binary | shasum -a 256 | awk '{print $1}')"
binary_sha="$(shasum -a 256 "$OUT/higgs" | awk '{print $1}')"
metallib_sha="$(shasum -a 256 "$OUT/mlx.metallib" | awk '{print $1}')"
build_info_tmp="$OUT/.BUILD-INFO.$$"
{
    echo "higgs_rev=$repo_rev"
    echo "higgs_worktree_status_sha256=$repo_dirty"
    echo "staged_source_tree_sha256=$stage_tree_sha"
    echo "staged_cargo_lock_sha256=$cargo_lock_sha"
    echo "builder_sha256=$builder_sha"
    echo "compat_patch_sha256=$compat_patch_sha"
    echo "mlx_rs_rev=$MLX_RS_REV"
    echo "mlx_rs_patch_sha256=$mlx_rs_patch_sha"
    echo "mlx_c_rev=$MLX_C_REV"
    echo "mlx_c_patch_sha256=$mlx_c_patch_sha"
    echo "mlx_core_tag=$MLX_CORE_TAG"
    echo "higgs_sha256=$binary_sha"
    echo "mlx_metallib_sha256=$metallib_sha"
} > "$build_info_tmp"
mv "$build_info_tmp" "$OUT/BUILD-INFO"

echo "Qwen4 MLX 0.32.5 server: $OUT/higgs"
echo "Matching metallib:         $OUT/mlx.metallib"
echo "Build metadata:            $OUT/BUILD-INFO"
echo
echo "Exact checkpoint test command:"
printf '%s\n' "HIGGS_QWEN4_CHECKPOINT=<snapshot> HIGGS_QWEN4_REFERENCE=<oracle.json> \\"
printf '  HIGGS_QWEN4_EXACT_LOGITS=1 %q --test\n' "$ROOT/scripts/build_qwen4_mlx0325.sh"

if [[ "$run_test" == 1 ]]; then
    : "${HIGGS_QWEN4_CHECKPOINT:?set HIGGS_QWEN4_CHECKPOINT for --test}"
    : "${HIGGS_QWEN4_REFERENCE:?set HIGGS_QWEN4_REFERENCE for --test}"
    export HIGGS_QWEN4_EXACT_LOGITS="${HIGGS_QWEN4_EXACT_LOGITS:-1}"
    python3 -c '
import fcntl
import subprocess
import sys

with open(sys.argv[1], "w") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    raise SystemExit(subprocess.run(sys.argv[2:]).returncode)
' "$GPU_LOCK" cargo test --locked --manifest-path "$STAGE/Cargo.toml" \
        -p higgs-models --release --test qwen4_checkpoint -- \
        --ignored --nocapture --test-threads=1
fi
