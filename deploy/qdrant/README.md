# Qdrant on the VM

PatchPulse's review search index. It runs on an Always Free Oracle VM (Arm) beside two other projects, with 4 GB of its memory and no public port: the VM's Caddy serves it over HTTPS.

| File | What it is |
|---|---|
| `compose.yaml` | The container: version, limits, storage |
| `site.caddy` | Its site in the VM's Caddy; snapshots, the dashboard and the cluster's own calls stay closed from outside |
| `setup.sh` | Makes the keys once, starts the container, writes the site file |

**Keys.** The nightly job holds the full key. Ask's API is public, so it holds a token that reads the review collection and writes its own counters, nothing else. Both live in `.env` on the VM and in GitHub's secrets, never in this repository.

## Set it up

1. Point the domain at the VM (an A record).
2. The VM's Caddy must import `/etc/caddy/sites/*.caddy`, mount `/opt/caddy-sites` there, share a Docker network named `edge`, and drop the `Api-Key` header from its default log: an error line holds the request's headers.
3. Copy this folder to the VM and run `./setup.sh <domain>`.
4. Reload Caddy: `docker exec <caddy container> caddy reload --config /etc/caddy/Caddyfile`.
5. `./setup.sh --show-keys` prints the three values for GitHub's secrets.

## Look after it

- **Update:** change the image tag and run `docker compose up -d --wait`. One minor version at a time.
- **New keys:** delete `QDRANT_API_KEY` from `.env`, add a new one (`openssl rand -hex 32`), run `docker compose up -d --wait`, then update both secrets. The token is signed with the full key, so both change.
- **A new collection name:** change it in `setup.sh`'s token as well.
- **If the VM is lost:** the index is a copy. Set it up again, then rebuild it from the database: `patchpulse-ml pull`, `patchpulse-ml retrieval load --target cloud`.
