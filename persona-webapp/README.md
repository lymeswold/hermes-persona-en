# Persona Configurator Webapp

A small FastAPI + static-HTML web UI for editing the `hermes-persona` plugin's
`persona-config.json` without hand-editing JSON. It reads/writes the live
config file and can (optionally) restart the Hermes gateway.

> This directory is bundled with the `hermes-persona-en` fork so the whole
> project transfers as one unit. The plugin itself lives at the repo root.

## What it does

- `GET  /api/config` — returns the current `persona-config.json`.
- `POST /api/config` — writes the posted JSON back to `persona-config.json`.
- `POST /api/restart` — runs `hermes gateway restart` (requires `hermes` on PATH).
- Serves a form UI at `/` for editing modules, weather, language, memory API, etc.

## Requirements

- Python 3.10+ (tested on 3.11)
- The `hermes-persona` plugin installed (so a `persona-config.json` exists)

## Install

```bash
cd persona-webapp
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

The backend resolves the config path from environment variables, so it works
on any machine layout:

- `HERMES_HOME` — Hermes home dir (default `~/.hermes`). The plugin is expected
  at `$HERMES_HOME/plugins/hermes-persona`.
- `HERMES_PERSONA_DIR` — override the plugin directory explicitly if it lives
  elsewhere (e.g. a custom profile).

```bash
# Linux / macOS
uvicorn backend.main:app --host 0.0.0.0 --port 55469

# Windows (PowerShell)
$env:HERMES_PERSONA_DIR = "$env:USERPROFILE\.hermes\plugins\hermes-persona"
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 0.0.0.0 --port 55469
```

Then open <http://localhost:55469>.

### Firewall

The port (default `55469`) must be allowed inbound if you access the UI from
another machine:

- **Linux:** `sudo ufw allow 55469/tcp` (or your distro's firewall).
- **Windows:** new inbound rule for TCP 55469 (PowerShell as Admin:
  `New-NetFirewallRule -DisplayName "Persona Configurator" -Direction Inbound -Protocol TCP -LocalPort 55469 -Action Allow`).

### Start on boot (no systemd on Windows)

- **Linux:** a systemd user unit (`persona-configurator.service`) shipped with
  the bundle/tarball; `systemctl --user enable --now persona-configurator`.
- **Windows:** use Task Scheduler to launch a batch file that activates the
  venv and runs uvicorn, or wrap it with `nssm` as a service.

## Notes / caveats

- The `/api/restart` button calls `hermes gateway restart`. That only works if
  `hermes` is on the shell PATH and the gateway is managed by Hermes — on
  Windows make sure the `hermes` executable is reachable from the service
  account, or just restart the gateway manually instead.
- The `mem_api` field in the UI is an optional memory POST endpoint
  (`http://localhost:8000/query` by default); leave it blank if unused.
- The backend writes `persona-config.json` verbatim — keep valid JSON.

## Machine-specific config

The bundled `persona-config.json` in this repo is the **author's example**
(originally `weather.location: London` with an English/Italian language rule).
It is tracked in the repo so the file exists, but on each machine you should
edit it to suit that host:

- **`weather.location`** — set to the machine's actual city (e.g. `Berlin`,
  `New York`) so the persona's weather context is correct.
- **`language`** — keep `English` (or your preferred language) so Hermes is
  not fed mixed-language context. The whole point of this English fork is to
  keep the persona's injected strings in English.
- **`mem_api`** — optional; leave blank unless you run a local memory endpoint.

On Linux the config file lives at `$HERMES_HOME/plugins/hermes-persona/
persona-config.json`. On Windows, after cloning to
`%USERPROFILE%\.hermes\plugins\hermes-persona`, edit that same path, or point
the webapp at a custom location with:

```powershell
$env:HERMES_PERSONA_DIR = "C:\path\to\hermes-persona"
```

Then start the webapp and use its UI at <http://localhost:55469> to edit and
save. Changes are written straight to `persona-config.json` — no commit
needed (the config is per-machine state, not repo state).
