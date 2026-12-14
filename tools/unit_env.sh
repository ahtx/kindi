# SPDX-License-Identifier: AGPL-3.0-only
# unit_env_add UNIT NAME VALUE [SERVICE]: sourced by the native installers (install_arc.sh, install_amd_native.sh,
# install_flashnext.sh). On a rerun over an existing systemd user unit, add NAME=VALUE when the unit sets no NAME
# anywhere (#112: units written before 1.1.2 have no KINDI_MAX_TOKENS, so their server ended replies at 1,024 tokens).
# A value the unit already has is kept as it is. Every other line stays as it is: the setting goes on a new
# Environment= line after the unit's last one (systemd adds it to the others). The unit is copied to UNIT.bak-<time>
# first, the change is printed as a diff, and the service is reloaded and restarted if it is running
# (KINDI_UNIT_NO_RELOAD=1: no systemctl, for tests). DRY=1: only says what it would do.
unit_env_add() {
    local unit=$1 name=$2 value=$3 svc=${4:-} bak tmp
    [ -f "$unit" ] || return 0
    # set in the unit or in a drop-in (UNIT.d/*.conf, e.g. systemctl --user edit): the user's value stays
    if grep -Eqs "^[[:space:]]*Environment=(.*[[:space:]\"])?$name=" "$unit" "$unit.d"/*.conf; then
        echo "${svc:-unit}: $unit sets $name already; kept as it is"
        return 0
    fi
    if ! grep -q '^\[Service\]' "$unit"; then
        echo "${svc:-unit}: $unit has no [Service] section; add $name=$value to its Environment yourself" >&2
        return 0
    fi
    if [ "${DRY:-0}" = 1 ]; then
        echo "  [dry-run] add Environment=$name=$value to $unit"
        return 0
    fi
    bak="$unit.bak-$(date +%Y%m%d-%H%M%S)"
    tmp="$unit.tmp.$$"
    cp -p "$unit" "$bak" || return 1
    # after the last Environment= line of [Service], else right after the [Service] header
    awk -v add="Environment=$name=$value" '
        { line[NR] = $0 }
        /^\[/ { sec = $0 }
        sec == "[Service]" && /^[[:space:]]*Environment=/ { last = NR }
        sec == "[Service]" && /^\[Service\]/ { head = NR }
        END {
            at = last ? last : head
            for (i = 1; i <= NR; i++) { print line[i]; if (i == at) print add }
        }' "$unit" > "$tmp" && cat "$tmp" > "$unit"   # (cat: the unit keeps its inode, owner and mode)
    rm -f "$tmp"
    echo "${svc:-unit}: added $name=$value to $unit (backup: $bak)"
    diff -u "$bak" "$unit"
    if [ "${KINDI_UNIT_NO_RELOAD:-0}" != 1 ] && command -v systemctl >/dev/null \
            && systemctl --user show-environment >/dev/null 2>&1; then
        systemctl --user daemon-reload
        [ -z "$svc" ] || systemctl --user try-restart "$svc.service"
    fi
    return 0
}
