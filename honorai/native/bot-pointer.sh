#!/system/bin/sh
# Persistent pointer: no UP between successive MOVE updates. Timeout/EOF releases.
set -u
display=$1
case "$display" in ''|*[!0-9]*) exit 2;; esac
held=0
px=0
py=0
last=0
release_pointer() {
    if [ "$held" -eq 1 ]; then
        input touchscreen -d "$display" motionevent UP "$px" "$py" >/dev/null 2>&1 || return 1
        held=0
    fi
}
trap release_pointer EXIT
trap 'exit 0' HUP INT TERM
printf 'READY\n'
while read -r -t 2 op seq x y ex ey duration; do
    case "$seq" in ''|*[!0-9]*) exit 3;; esac
    if [ "$seq" -le "$last" ]; then printf 'ERR sequence\n'; exit 3; fi
    last=$seq
    event=NONE
    case "$op" in
        R)
            state=$(dumpsys input 2>/dev/null) || exit 4
            encoded=$(printf '%s' "$state" | base64 -w 0) || exit 4
            printf 'ROUTE %s %s\n' "$seq" "$encoded"
            continue
            ;;
        Z)
            cmd input help >/dev/null 2>&1 || exit 4
            event=PROBE
            ;;
        T|S)
            case "$x:$y:$ex:$ey:$duration" in *[!0-9:]*) printf 'ERR coordinates\n'; exit 3;; esac
            if [ -z "$x" ] || [ -z "$y" ] || [ -z "$ex" ] || [ -z "$ey" ] || [ -z "$duration" ]; then exit 3; fi
            if [ "$x" -gt 32767 ] || [ "$y" -gt 32767 ] || [ "$ex" -gt 32767 ] || [ "$ey" -gt 32767 ] || [ "$duration" -gt 700 ]; then exit 3; fi
            # Never overlap the continuous movement pointer and another gesture.
            release_pointer || exit 4
            if [ "$op" = T ]; then
                printf 'BEGIN %s TAP\n' "$seq"
                cmd input touchscreen -d "$display" tap "$x" "$y" || exit 4
                event=TAP
            else
                if [ "$duration" -lt 50 ]; then exit 3; fi
                printf 'BEGIN %s SWIPE\n' "$seq"
                cmd input touchscreen -d "$display" swipe "$x" "$y" "$ex" "$ey" "$duration" || exit 4
                event=SWIPE
            fi
            ;;
        D|M)
            case "$x:$y" in *[!0-9:]*) printf 'ERR coordinates\n'; exit 3;; esac
            if [ -z "$x" ] || [ -z "$y" ] || [ "$x" -gt 32767 ] || [ "$y" -gt 32767 ]; then exit 3; fi
            if [ "$op" = D ]; then
                if [ "$held" -eq 1 ]; then printf 'ERR duplicate_down\n'; exit 3; fi
                held=1
                event=DOWN
            else
                if [ "$held" -ne 1 ]; then printf 'ERR move_without_down\n'; exit 3; fi
                event=MOVE
            fi
            px=$x
            py=$y
            printf 'BEGIN %s %s\n' "$seq" "$event"
            if ! input touchscreen -d "$display" motionevent "$event" "$px" "$py"; then exit 4; fi
            ;;
        H) ;;
        U)
            if [ "$held" -eq 1 ]; then release_pointer || exit 4; event=UP; fi
            ;;
        Q)
            if [ "$held" -eq 1 ]; then release_pointer || exit 4; event=UP; fi
            printf 'OK %s %s %s\n' "$seq" "$held" "$event"
            exit 0
            ;;
        *) printf 'ERR operation\n'; exit 3;;
    esac
    printf 'OK %s %s %s\n' "$seq" "$held" "$event"
done
release_pointer || exit 4
printf 'STOP watchdog_or_eof pointer_down=%s\n' "$held"
