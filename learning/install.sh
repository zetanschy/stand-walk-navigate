#!/usr/bin/env bash
#
# install.sh — overlay the Hybriped learning code onto its frameworks.
#
# Two overlay targets:
#   • isaaclab/   -> a stock IsaacLab checkout            ($ISAACLAB_PATH)
#   • robot_lab/  -> the robot_lab extension (a fork)     ($ROBOT_LAB_PATH, default $ISAACLAB_PATH/robot_lab)
#
# Each overlay = custom files (copied/symlinked into place) + a patch with the local
# modifications to that framework's tracked files. The frameworks themselves are NOT
# vendored here — clone them first.
#
# Usage:
#   ISAACLAB_PATH=/path/to/IsaacLab ./install.sh            # copy (default)
#   ISAACLAB_PATH=/path/to/IsaacLab ./install.sh --symlink  # symlink (edits stay live)
#   ROBOT_LAB_PATH=/path/to/robot_lab ...                   # override robot_lab location
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$HERE/.." && pwd)"
ISAACLAB_PATH="${ISAACLAB_PATH:-$HOME/IsaacLab}"
ROBOT_LAB_PATH="${ROBOT_LAB_PATH:-$ISAACLAB_PATH/robot_lab}"
MODE="copy"; [[ "${1:-}" == "--symlink" ]] && MODE="symlink"

link_or_copy() {  # link_or_copy <src> <dst>
  mkdir -p "$(dirname "$2")"
  if [[ "$MODE" == "symlink" ]]; then ln -sfn "$1" "$2"; else cp -a "$1" "$2"; fi
}

# overlay_files <module-subdir> <dst-root> [path-rewrite-sed]
#   copies every file under <module-subdir> to <dst-root>, optionally rewriting the
#   relative path with a sed expression (used to map scripts/rsl_rl -> scripts/reinforcement_learning/rsl_rl).
overlay_files() {
  local base="$1" dstroot="$2" rewrite="${3:-}"
  while IFS= read -r f; do
    local rel="${f#$base/}"
    [[ -n "$rewrite" ]] && rel="$(printf '%s' "$rel" | sed -E "$rewrite")"
    link_or_copy "$f" "$dstroot/$rel"
  done < <(find "$base" -type f)
}

apply_patch() {  # apply_patch <repo> <patch>
  local repo="$1" patch="$2"
  [[ -f "$patch" ]] || return 0
  if git -C "$repo" apply --check "$patch" 2>/dev/null; then
    git -C "$repo" apply "$patch"; echo "   patch applied: $(basename "$patch")"
  elif git -C "$repo" apply --check --reverse "$patch" 2>/dev/null; then
    echo "   patch already applied (skipped): $(basename "$patch")"
  else
    echo "   WARNING: $(basename "$patch") did not apply cleanly. Try: git -C $repo apply --3way $patch" >&2
  fi
}

# ---------------------------------------------------------------- IsaacLab overlay
if [[ -d "$ISAACLAB_PATH/source/isaaclab_tasks" ]]; then
  echo ">> IsaacLab overlay -> $ISAACLAB_PATH ($MODE)"
  overlay_files "$HERE/isaaclab/source"   "$ISAACLAB_PATH/source"
  overlay_files "$HERE/isaaclab/scripts"  "$ISAACLAB_PATH/scripts" 's#^rsl_rl/#reinforcement_learning/rsl_rl/#'
  apply_patch   "$ISAACLAB_PATH" "$HERE/isaaclab/patches/isaaclab_upstream.patch"
else
  echo "ERROR: '$ISAACLAB_PATH' is not an IsaacLab checkout. Clone https://github.com/isaac-sim/IsaacLab first." >&2
  exit 1
fi

# ---------------------------------------------------------------- robot_lab overlay
if [[ -d "$ROBOT_LAB_PATH/source/robot_lab" ]]; then
  echo ">> robot_lab overlay -> $ROBOT_LAB_PATH ($MODE)"
  overlay_files "$HERE/robot_lab/source"  "$ROBOT_LAB_PATH/source"
  overlay_files "$HERE/robot_lab/scripts" "$ROBOT_LAB_PATH/scripts"
  apply_patch   "$ROBOT_LAB_PATH" "$HERE/robot_lab/patches/robot_lab_upstream.patch"
  echo "   NOTE: robot_lab's Hybriped task imports WHEELED_HYBRIPED_CFG from isaaclab_assets,"
  echo "         which the IsaacLab overlay above installs — run both."
else
  echo ">> robot_lab not found at '$ROBOT_LAB_PATH' — skipping. Clone https://github.com/fan-ziqi/robot_lab there to enable the RobotLab-* tasks." >&2
fi

# ---------------------------------------------------------------- asset path note
DESKTOP_ASSETS="/home/zetans/Desktop/rl_hybriped/assets"
if [[ ! -e "$DESKTOP_ASSETS" ]]; then
  echo ">> NOTE: robot USD paths are hard-coded under $DESKTOP_ASSETS. To satisfy them:"
  echo "     mkdir -p $(dirname "$DESKTOP_ASSETS") && ln -s '$REPO_ROOT/assets' '$DESKTOP_ASSETS'"
fi
echo ">> Done."
