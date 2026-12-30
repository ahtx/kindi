# SPDX-License-Identifier: AGPL-3.0-only
# native_cmd SVC PY [KINDI ARGS...]: sourced by the native installers (install_flashnext.sh, install_dsv41.sh,
# install_arc.sh, install_vulkan.sh, install_amd_native.sh). A native install runs its server as a systemd user unit
# ($PY -m kindi with PYTHONPATH set in the unit) and put no kindi command on the PATH, so `kindi bench` was not found
# (#138). This writes ~/.local/bin/SVC (for example kindi-qwen4tf), a small wrapper that reads the unit's Environment=
# and WorkingDirectory= lines (and its drop-ins) when it runs, then runs PY -m kindi [KINDI ARGS...] "$@". When no
# kindi command exists yet, ~/.local/bin/kindi links to it. bench and verify need the card: while SVC.service runs,
# the wrapper says so and how to stop it, instead of failing on a busy card (KINDI_IGNORE_SERVICE=1 runs anyway).
# KINDI_BIN_DIR replaces ~/.local/bin and KINDI_UNIT_DIR replaces ~/.config/systemd/user (tests). DRY=1: only says
# what it would do. Prints its lines through say() when the installer has one.
native_cmd() {
    local svc=$1 py=$2; shift 2
    local bin=${KINDI_BIN_DIR:-$HOME/.local/bin}
    local unit=${KINDI_UNIT_DIR:-$HOME/.config/systemd/user}/$svc.service
    local out=$bin/$svc extra="" a q link=0 msg
    for a in "$@"; do printf -v q '%q' "$a"; extra="$extra $q"; done
    _nc_say() { if declare -F say > /dev/null; then say "$*"; else echo "$svc: $*"; fi; }
    if [ "${DRY:-0}" = 1 ]; then
        _nc_say "would write $out (the kindi command for $svc.service: $py -m kindi$extra with the unit's settings)"
        return 0
    fi
    mkdir -p "$bin" || return 1
    cat > "$out.tmp.$$" <<EOF
#!/usr/bin/env bash
# $svc: the kindi command of the $svc.service native install (written by Kindi's installer; rerun it to rewrite).
# It runs $py -m kindi with the settings of $unit, so bench, verify and the
# other kindi commands see what the server sees.
UNIT=$(printf '%q' "$unit")
SVC=$(printf '%q' "$svc")
[ -f "\$UNIT" ] || { echo "\$SVC: \$UNIT is missing: rerun the installer for this model" >&2; exit 1; }
for f in "\$UNIT" "\$UNIT.d"/*.conf; do
    [ -f "\$f" ] || continue
    set -f
    while IFS= read -r l || [ -n "\$l" ]; do
        case "\$l" in
            WorkingDirectory=*) cd "\${l#WorkingDirectory=}" || exit 1 ;;
            Environment=*) for kv in \${l#Environment=}; do kv=\${kv#\\"}; kv=\${kv%\\"}; case "\$kv" in [A-Za-z_]*=*) export "\$kv" ;; esac; done ;;
        esac
    done < "\$f"
    set +f
done
case " \$* " in
    *" bench "*|*" verify "*)
        if [ "\${KINDI_IGNORE_SERVICE:-0}" != 1 ] && systemctl --user is-active --quiet "\$SVC.service" 2>/dev/null; then
            echo "\$SVC: \$SVC.service is running and holds the card, so this command cannot use it now." >&2
            echo "  stop the server:   systemctl --user stop \$SVC.service" >&2
            echo "  then run this command again, and start the server again: systemctl --user start \$SVC.service" >&2
            exit 2
        fi ;;
esac
exec $(printf '%q' "$py") -m kindi$extra "\$@"
EOF
    chmod 755 "$out.tmp.$$" && mv -f "$out.tmp.$$" "$out" || return 1
    if [ ! -e "$bin/kindi" ] && [ ! -L "$bin/kindi" ] && ! command -v kindi > /dev/null 2>&1; then
        ln -s "$svc" "$bin/kindi" && link=1
    fi
    msg="the kindi command for this model: $svc (for example: $svc bench)"
    [ $link = 1 ] && msg="$msg; kindi runs it too"
    _nc_say "$msg"
    case ":$PATH:" in
        *":$bin:"*) ;;
        *) _nc_say "$bin is not on your PATH: add  export PATH=\"$bin:\$PATH\"  to ~/.bashrc, then open a new shell" ;;
    esac
}
