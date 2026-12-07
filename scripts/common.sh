# Shared by every ops script. Sourced on the hub (rank 0's node); rank r lives on node r = NODE_IPS[r].
# Reads ../cluster.env (or $HY4_CLUSTER_ENV) and defines run_on and the process pattern.
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
CLUSTER_ENV=${HY4_CLUSTER_ENV:-$REPO/cluster.env}
[ -f "$CLUSTER_ENV" ] || { echo "missing $CLUSTER_ENV: cp cluster.env.example cluster.env and edit it" >&2; exit 1; }
# shellcheck source=/dev/null
source "$CLUSTER_ENV"

WORLD=8
[ "${#NODE_IPS[@]}" = $WORLD ] && [ "${#NODE_USERS[@]}" = $WORLD ] && [ "${#NODE_NAMES[@]}" = $WORLD ] ||
  { echo "cluster.env: NODE_IPS, NODE_USERS and NODE_NAMES need exactly $WORLD entries" >&2; exit 1; }
RANKS=(0 1 2 3 4 5 6 7)
# shellcheck disable=SC2206
SSHOPT=($SSH_OPTS)
RUN=$HOME/$HY4_DIR/run            # on the hub; every node has the same layout under its own home
# Matches only our Hy4 ranks (any binary name starting tensorfold-native). The [t] keeps pgrep/pkill from matching
# the shell that carries this pattern.
PAT='[t]ensorfold-native[-a-z0-9]* serve --backend cuda --tp 8'

run_on() {  # run_on <rank> <command>: local bash for rank 0 (the hub), ssh for the others
  if [ "$1" = 0 ]; then bash -c "$2"; else timeout "${RUN_TIMEOUT:-15}" ssh -n "${SSHOPT[@]}" "${NODE_USERS[$1]}@${NODE_IPS[$1]}" "$2"; fi
}
copy_to() {  # copy_to <rank> <dest dir relative to that node's home> <files...>
  local r=$1 d=$2; shift 2
  if [ "$r" = 0 ]; then mkdir -p "$HOME/$d" && cp -f "$@" "$HOME/$d/"; else scp -q "${SSHOPT[@]}" "$@" "${NODE_USERS[$r]}@${NODE_IPS[$r]}:$d/"; fi
}
