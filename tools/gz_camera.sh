#!/bin/bash
# Points the Gazebo view of the browser session (the gz GUI running in the
# unibotics container) at the robot, for recording videos. Any practice.
#
#   tools/gz_camera.sh follow [model] [view]   keep the camera on the robot from one side
#   tools/gz_camera.sh tune [model] [view]     follow, adjust the view live with the keys, and on
#                                              Ctrl+C (or q) keep it and print the follow command
#                                              that gives it back
#   tools/gz_camera.sh offset x y z            change the follow offset only (m)
#   tools/gz_camera.sh stop                    stop following (free camera again)
#   tools/gz_camera.sh top x y height          fixed top-down view centred on (x, y)
#   tools/gz_camera.sh list                    models in the world
#
# view: behind (default), front, left, right (side = right), iso (= iso-right),
# iso-left, top, or "x y z" (m). model: the robot's gz name; if left out, the first
# known robot in the world is used.
#
# Gazebo cannot tell whether the robot is hidden behind something (no visibility or
# raycast service in the GUI, and the GUI's image is not published): tune a view
# that works for the run once, then reuse it with follow.
#
# The GUI's camera plugin does the work (services /gui/follow, /gui/follow/offset,
# /gui/move_to/pose, Gazebo Harmonic 8.x); the offset is in the robot's frame, so
# "behind" stays behind it when it turns. Same as right-click > Follow in the
# entity tree, but with the offset chosen. The camera keeps looking at the robot.
#
# Container and gz partition can be changed with CONTAINER= and GZ_PARTITION=
# (the browser session uses the default partition).

CONTAINER=${CONTAINER:-unibotics}
ROBOTS="logistic_holonomic_robot logistic_ackermann_robot autonomous_car quadrotor drone vacuum_cleaner roomba"

gz_() {     # GZ_PARTITION only passed when set: empty is not the same as gz's default
    if [ -n "$GZ_PARTITION" ]; then
        docker exec -e GZ_PARTITION="$GZ_PARTITION" "$CONTAINER" gz "$@"
    else
        docker exec "$CONTAINER" gz "$@"
    fi
}

call() {    # service, request type, request
    gz_ service -s "$1" --reqtype "$2" --reptype gz.msgs.Boolean --timeout 3000 --req "$3"
}

models() {
    gz_ model --list 2>/dev/null | sed -n 's/^ *- //p'
}

robot() {
    local all
    all=$(models)
    for r in $ROBOTS; do
        echo "$all" | grep -qx "$r" && { echo "$r"; return; }
    done
    echo "no known robot in the world, give its name (tools/gz_camera.sh list)" >&2
    exit 1
}

offset() {  # view name -> "x y z"
    case "$1" in
        behind|"") echo "-3.0 0.0 2.0" ;;
        front) echo "3.0 0.0 2.0" ;;
        right|side) echo "0.0 -4.0 2.0" ;;
        left) echo "0.0 4.0 2.0" ;;
        iso|iso-right) echo "-3.0 -3.0 3.5" ;;
        iso-left) echo "-3.0 3.0 3.5" ;;
        top) echo "-0.01 0.0 9.0" ;;    # a hair behind: straight above makes the look-at direction undefined
        *) echo "$*" ;;
    esac
}

set_offset() {
    read -r x y z <<< "$1"
    call /gui/follow/offset gz.msgs.Vector3d "x: $x, y: $y, z: $z"
}

# Offset "x y z" times a factor, or with dz added to z
scale() {
    awk -v f="$2" '{printf "%.2f %.2f %.2f", $1 * f, $2 * f, $3 * f}' <<< "$1"
}

raise() {
    awk -v d="$2" '{z = $3 + d; if (z < 0.3) z = 0.3; printf "%.2f %.2f %.2f", $1, $2, z}' <<< "$1"
}

# Offset "x y z" turned about the robot's vertical axis by deg
orbit() {
    awk -v d="$2" '{a = d * 3.14159265 / 180; printf "%.2f %.2f %.2f", $1 * cos(a) - $2 * sin(a), $1 * sin(a) + $2 * cos(a), $3}' <<< "$1"
}

TUNE_KEYS="  arrows   <- / -> orbit round the robot 15 deg, up / down: camera up / down 0.5 m
  + / -    closer / further
  b f l r  behind, front, left, right     i / o  iso right / left     t  top
  x        stop following and quit
  Ctrl+C   (or q) keep this view and quit: prints the follow command for it"

tune() {    # model, offset: one key per change; on exit print the command that gives it back
    local model=$1 key rest next
    cur=$2
    trap 'echo; echo; echo "final offset: $cur"; echo "tools/gz_camera.sh follow $model \"$cur\""; exit 0' INT
    echo "following $model"
    echo "$TUNE_KEYS"
    while true; do
        printf "\r\033[Koffset %s > " "$cur"
        IFS= read -rsn1 key || break
        next=""
        if [ "$key" = $'\e' ]; then    # arrow keys: ESC [ A/B/C/D
            IFS= read -rsn2 -t 0.1 rest
            case "$rest" in
                "[A") next=$(raise "$cur" 0.5) ;;
                "[B") next=$(raise "$cur" -0.5) ;;
                "[C") next=$(orbit "$cur" 15) ;;    # right arrow: the camera moves to its right
                "[D") next=$(orbit "$cur" -15) ;;
            esac
        else
            case "$key" in
                b) next=$(offset behind) ;;
                f) next=$(offset front) ;;
                l) next=$(offset left) ;;
                r) next=$(offset right) ;;
                i) next=$(offset iso-right) ;;
                o) next=$(offset iso-left) ;;
                t) next=$(offset top) ;;
                +) next=$(scale "$cur" 0.8) ;;
                -) next=$(scale "$cur" 1.25) ;;
                x) call /gui/follow gz.msgs.StringMsg 'data: ""' >/dev/null; echo; echo "stopped following"; exit 0 ;;
                q) kill -INT $$ ;;
            esac
        fi
        if [ -n "$next" ]; then
            cur=$next
            set_offset "$cur" >/dev/null
        fi
    done
}

# Model and view from the arguments (the model may be left out)
pick() {
    model=$1
    if [ -z "$model" ] || ! models | grep -qx "$model"; then    # first argument is a view, not a model
        model=$(robot)
        view=("$@")
    else
        view=("${@:2}")
    fi
}

case "$1" in
    follow|tune)
        mode=$1
        shift
        pick "$@"
        cur=$(offset "${view[@]}")
        set_offset "$cur" >/dev/null
        call /gui/follow gz.msgs.StringMsg "data: \"$model\"" >/dev/null
        if [ "$mode" = tune ]; then
            tune "$model" "$cur"
        else
            echo "following $model from $cur"
        fi
        ;;
    offset)
        shift
        set_offset "$*"
        ;;
    stop)
        call /gui/follow gz.msgs.StringMsg 'data: ""'
        ;;
    top)    # camera at height looking straight down (pitch 90 deg), image top = +x
        x=${2:-0}; y=${3:-0}; h=${4:-15}
        call /gui/follow gz.msgs.StringMsg 'data: ""' >/dev/null
        call /gui/move_to/pose gz.msgs.GUICamera \
            "pose: {position: {x: $x, y: $y, z: $h}, orientation: {x: 0, y: 0.7071068, z: 0, w: 0.7071068}}"
        ;;
    list)
        models
        ;;
    *)
        sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
        exit 1
        ;;
esac
