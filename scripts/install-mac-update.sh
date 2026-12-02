#!/usr/bin/env bash
set -u

if [[ $# -lt 4 ]]; then
    exit 2
fi

parent_pid="$1"
installed="$2"
replacement="$3"
staging="$4"
backup="$staging/previous.app"
prefix="$installed/Contents/"

fail() {
    /usr/bin/osascript -e 'display alert "AcpmRuntime 更新未完成" message "请从 AcpmRuntime 的「检查更新」重试，或前往 GitHub Releases 下载安装包。"' >/dev/null 2>&1 || true
    exit 1
}

find_bundle_pids() {
    /bin/ps -axo pid=,comm= | /usr/bin/awk -v prefix="$prefix" '
        {
            pid = $1
            $1 = ""
            sub(/^[[:space:]]+/, "", $0)
            if (index($0, prefix) == 1) {
                print pid
            }
        }
    '
}

# Wait outside the app bundle until the main app and every helper
# (acpmd, acpm-worker-mlx, acpm-worker-speech) launched from this path exit.
for ((attempt=0; attempt<150; attempt++)); do
    parent_alive=0
    if kill -0 "$parent_pid" 2>/dev/null; then
        parent_alive=1
    fi
    child_pids="$(find_bundle_pids)" || fail

    if [[ "$parent_alive" == "0" && -z "$child_pids" ]]; then
        break
    fi

    if [[ "$parent_alive" == "0" && -n "$child_pids" ]]; then
        if ((attempt == 25)); then
            for pid in $child_pids; do
                kill -TERM "$pid" 2>/dev/null || true
            done
        elif ((attempt == 50)); then
            for pid in $child_pids; do
                kill -KILL "$pid" 2>/dev/null || true
            done
        fi
    fi

    /bin/sleep 0.2
done

if ((attempt == 150)); then
    /bin/rm -rf "$staging"
    fail
fi

if ! /bin/mv "$installed" "$backup"; then
    /bin/rm -rf "$staging"
    fail
fi

if ! /bin/mv "$replacement" "$installed"; then
    if /bin/mv "$backup" "$installed"; then
        /bin/rm -rf "$staging"
        /usr/bin/open -a "$installed" >/dev/null 2>&1 || true
    fi
    fail
fi

/usr/bin/xattr -dr com.apple.quarantine "$installed" >/dev/null 2>&1 || true

# Launch via Launch Services so macOS resolves permissions and Login Item state normally.
if /usr/bin/open -a "$installed"; then
    /bin/rm -rf "$staging"
else
    remaining_pids="$(find_bundle_pids)" || fail
    if [[ -z "$remaining_pids" ]]; then
        if /bin/mv "$installed" "$staging/failed.app" && /bin/mv "$backup" "$installed"; then
            /bin/rm -rf "$staging"
            /usr/bin/open -a "$installed" >/dev/null 2>&1 || true
        fi
    fi
    fail
fi
