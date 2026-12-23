#!/usr/bin/env bash
# Set up PatchPulse's Qdrant on the VM: make the keys once, write Caddy's site file, start it.
#   ./setup.sh <domain> [sites folder, default /opt/caddy-sites]
#   ./setup.sh --show-keys     print the values for the three GitHub secrets (never share them)
# Safe to run again: existing keys stay.
set -euo pipefail
cd "$(dirname "$0")"
umask 077

b64url() { openssl base64 -A | tr '+/' '-_' | tr -d '='; }

# Ask's key (pp-api is public): it reads the reviews and writes its own counters, nothing else.
ask_token() {
  local head body
  head="$(printf '{"alg":"HS256","typ":"JWT"}' | b64url)"
  body="$(printf '{"access":[{"collection":"reviews_v1","access":"r"},{"collection":"ask_limits","access":"rw"}]}' | b64url)"
  printf '%s.%s.%s' "$head" "$body" \
    "$(printf '%s.%s' "$head" "$body" | openssl dgst -sha256 -hmac "$QDRANT_API_KEY" -binary | b64url)"
}

if [[ "${1:-}" == "--show-keys" ]]; then
  source ./.env
  echo "PP_QDRANT_URL          https://$QDRANT_DOMAIN:443"
  echo "PP_QDRANT_API_KEY      $QDRANT_API_KEY"
  echo "PP_QDRANT_ASK_API_KEY  $(ask_token)"
  exit 0
fi

[[ $# -ge 1 ]] || { echo "usage: $0 <domain> [sites folder]" >&2; exit 2; }
DOMAIN="$1"
SITES="${2:-/opt/caddy-sites}"
[[ "$DOMAIN" =~ ^[a-z0-9.-]+$ ]] || { echo "not a domain: $DOMAIN" >&2; exit 2; }
[[ -d "$SITES" ]] || { echo "no folder $SITES: deploy the Caddy change first" >&2; exit 1; }

if [[ ! -f .env ]]; then
  {
    echo "QDRANT_DOMAIN=$DOMAIN"
    echo "QDRANT_API_KEY=$(openssl rand -hex 32)"
  } > .env
  echo "keys made in $(pwd)/.env"
fi

docker compose up -d --wait
sed "s/__DOMAIN__/$DOMAIN/" site.caddy > "$SITES/patchpulse-qdrant.caddy"
chmod 644 "$SITES/patchpulse-qdrant.caddy"
echo "Qdrant is running. Next: reload Caddy (README.md, step 4)."
