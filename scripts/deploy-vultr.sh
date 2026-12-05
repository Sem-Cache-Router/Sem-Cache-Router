#!/usr/bin/env bash
# Move a server to the latest main, rebuild only the gateway, and prove it still works.
#
# Run from your own machine, over ssh. Nothing about the server is kept in the
# repository: it is described by the environment.
#
#   DEPLOY_HOST      the server's address (required)
#   DEPLOY_USER      ssh user, default root
#   DEPLOY_KEY       path to the ssh key, default whatever ssh would use
#   DEPLOY_DIR       the checkout on the server, default /opt/semcache
#   DEPLOY_URL       where the gateway answers from outside, default https://$DEPLOY_HOST
#   DEPLOY_API_KEY   a caller key for the smoke test, default demo
#
# Usage:
#   scripts/deploy-vultr.sh            deploy origin/main, then smoke test
#   scripts/deploy-vultr.sh --check    only report the commit, containers and health
#   scripts/deploy-vultr.sh --ref X    deploy branch or tag X instead of main
#   scripts/deploy-vultr.sh --force    deploy even if someone else is logged in
#
# It refuses to restart the gateway while another person is logged in to the server,
# since a restart cuts off whatever they were doing. The observability stack is never
# started: Prometheus and Grafana do not fit beside the gateway on a small server.
source "$(dirname "$0")/common.sh"

MODE=deploy; REF=main; FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --check) MODE=check ;;
    --force) FORCE=1 ;;
    --ref)   shift; REF="${1:-}" ;;
    -h|--help) sed -n '2,/^source/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) die "unknown option: $1 (try --help)" ;;
  esac
  shift
done

[ -n "${DEPLOY_HOST:-}" ] || die "set DEPLOY_HOST to the server's address (see --help)"
[[ "$REF" =~ ^[A-Za-z0-9._/-]+$ ]] || die "that is not a branch or tag name: $REF"
DEPLOY_USER="${DEPLOY_USER:-root}"
DEPLOY_DIR="${DEPLOY_DIR:-/opt/semcache}"
DEPLOY_URL="${DEPLOY_URL:-https://$DEPLOY_HOST}"
DEPLOY_API_KEY="${DEPLOY_API_KEY:-demo}"

SSH_OPTS=(-o BatchMode=yes -o ConnectTimeout=15)
[ -z "${DEPLOY_KEY:-}" ] || SSH_OPTS+=(-i "$DEPLOY_KEY")
remote() { command ssh "${SSH_OPTS[@]}" "$DEPLOY_USER@$DEPLOY_HOST" "$@"; }
in_checkout() { remote "cd '$DEPLOY_DIR' && $*"; }

FAILS=0
fail() { echo "${RED}FAIL${RESET} $*"; FAILS=$((FAILS + 1)); }

health_ok() { curl -fsS -m 10 "$DEPLOY_URL/health" 2>/dev/null | grep -q '"status":"ok"'; }

json_field() {  # json_field FIELD < json: print a top level or dotted field, empty if absent
  python3 -c '
import json, sys
try:
    value = json.load(sys.stdin)
    for part in sys.argv[1].split("."):
        value = value[part]
    print(value)
except Exception:
    pass' "$1"
}

smoke_test() {
  step "Smoke test against $DEPLOY_URL"
  health_ok && ok "/health is ok" || fail "/health is not ok"
  for page in / /demo /savings /how-it-works /risks /evidence /models /config; do
    code="$(curl -s -m 15 -o /dev/null -w '%{http_code}' "$DEPLOY_URL$page" || true)"
    [ "$code" = "200" ] && ok "$page" || fail "$page answered $code"
  done

  local model question first second status billed reply
  reply="$(mktemp)"
  trap 'rm -f "$reply"' RETURN
  model="$(curl -s -m 15 "$DEPLOY_URL/models" | json_field default)"
  [ -n "$model" ] || { fail "/models named no default model"; return; }
  question="Deploy check $(date +%s): name one planet."
  ask() {
    curl -s -m 120 -o "$reply" -w '%{http_code}' \
      -H "Authorization: Bearer $DEPLOY_API_KEY" -H "Content-Type: application/json" \
      -d "{\"model\":\"$model\",\"max_tokens\":60,\"messages\":[{\"role\":\"system\",\"content\":\"Answer in one word.\"},{\"role\":\"user\",\"content\":\"$question\"}]}" \
      "$DEPLOY_URL/v1/chat/completions" || true
  }
  first="$(ask)"
  if [ "$first" != "200" ]; then
    # A hosted provider that is rate limited or down is not a failed deploy.
    warn "$model answered HTTP $first, so the cache check was skipped (the provider, not the deploy)"
    return
  fi
  second="$(ask)"
  status="$(json_field semcache_status < "$reply")"
  billed="$(json_field semcache_tokens.billed < "$reply")"
  if [ "$second" = "200" ] && [ "$status" = "exact_hit" ] && [ "$billed" = "0" ]; then
    ok "asked twice on $model: the second was an exact hit, 0 tokens billed"
  else
    fail "the repeat was $status (HTTP $second, billed $billed), expected an exact hit billing 0"
  fi
}

step "Server $DEPLOY_USER@$DEPLOY_HOST"
current="$(in_checkout 'git rev-parse --short HEAD && git log -1 --format=%s' | tr '\n' ' ')" \
  || die "cannot reach the server or its checkout at $DEPLOY_DIR"
echo "running: $current"
in_checkout "docker ps --format '{{.Names}}  {{.Status}}'" | sed 's/^/  /'

if [ "$MODE" = check ]; then
  health_ok && ok "gateway health is ok" || fail "gateway health is not ok"
  [ "$FAILS" -eq 0 ] || exit 1
  exit 0
fi

others="$(remote 'who | wc -l' | tr -d ' ')"
if [ "$others" != "0" ] && [ "$FORCE" -ne 1 ]; then
  die "$others other login(s) on the server; restarting the gateway would cut them off. Ask them to finish, or use --force"
fi

step "Fetching $REF"
target="$(in_checkout "git fetch -q origin '$REF' --depth 40 && git rev-parse --short FETCH_HEAD")" \
  || die "could not fetch $REF on the server"
echo "target:  $target"

if [ "${current%% *}" = "$target" ]; then
  ok "the server already runs $target; no rebuild needed"
else
  step "Rebuilding the gateway"
  in_checkout "git checkout -q -f FETCH_HEAD"
  remote "cd '$DEPLOY_DIR' && bash -s" <<'REMOTE'
set -euo pipefail
files=()
for f in docker-compose.yml docker-compose.override.yml docker-compose.ollama.yml; do
  if [ -f "$f" ]; then files+=(-f "$f"); fi
done
docker compose "${files[@]}" up -d --build gateway
REMOTE
  step "Waiting for the gateway"
  for _ in $(seq 1 45); do
    health_ok && break
    sleep 2
  done
  health_ok && ok "the gateway is healthy" || die "the gateway did not become healthy within 90 s"
fi

smoke_test

step "Result"
echo "server now runs: $(in_checkout 'git rev-parse --short HEAD && git log -1 --format=%s' | tr '\n' ' ')"
if [ "$FAILS" -ne 0 ]; then
  die "$FAILS check(s) failed"
fi
ok "deployed and verified"
