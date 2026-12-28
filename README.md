<img src="assets/brand/tavi.svg" width="76" alt="Tavi" />

# Tavi API

Tavi API is [Aperfold](https://aperfold.vercel.app)’s local gateway for **Thread 1**, **Dabl 1**, and **Fimno 1**. It connects [Tavi Code](https://github.com/mibuchik/tavi-code), [Tavi Desktop](https://github.com/mibuchik/tavi-desktop), and clients that use OpenAI or Anthropic protocols to a local `llama-server`.

## Install

Use Python 3.12 or later and Git on Linux, macOS, or Windows. Install the CLI with `uv` or run the pip command inside a virtual environment.

```bash
uv tool install git+https://github.com/mibuchik/tavi-api.git
# Or, in an active virtual environment
python -m pip install git+https://github.com/mibuchik/tavi-api.git
```

Run a local `llama-server` with the models you need. The gateway expects it at `http://127.0.0.1:11435` by default. Model weights and the inference server are installed separately.

## Start the gateway

```bash
tavi-api init
tavi-api serve
```

In another terminal, run `tavi-api doctor` to check the gateway, authentication, and upstream connection. On Linux, the [systemd user unit](systemd/tavi-api.service) assumes the CLI is installed in `~/.local/bin`.

You can also launch an installed client directly. The launcher initializes a personal key and starts a local gateway when needed.

```bash
tavi-api launch tavi
tavi-api launch tavi --model thread-1
tavi-api launch tavi --model dabl-1#high -- run "Review this diff"
tavi-api launch claude
tavi-api launch opencode
tavi-api launch aider --model fimno-1
tavi-api launch codex
```

With `--model`, Tavi Code runs in standalone mode. The launcher sets the provider and model in `TAVI_CONFIG_CONTENT` for that process only. Omit `--model` to use your saved configuration.

## Models and routing

| Model | Request alias | Upstream override |
| --- | --- | --- |
| [Thread 1](https://huggingface.co/Aperfold/Thread-1-73B-GGUF) | `thread-1` | `TAVI_API_THREAD_MODEL` |
| [Dabl 1](https://huggingface.co/Aperfold/Dabl-1-GGUF) | `dabl-1` | `TAVI_API_DABL_MODEL` |
| [Fimno 1](https://huggingface.co/Aperfold/Fimno-1-9B-GGUF) | `fimno-1` | `TAVI_API_FIMNO_MODEL` |
| Tavi Auto | `tavi-auto` | Selects Fimno 1 or Dabl 1 |

Tavi Auto uses Fimno 1 for everyday tasks and Dabl 1 for heavier requests. Select Thread 1 explicitly. Haiku and Sonnet aliases select Fimno 1 at different effort levels. Opus aliases select Dabl 1.

A request can use a display name, alias, or existing model ID. Append an effort suffix such as `thread-1#high` to override the default. Inspect a routing decision without running inference.

```bash
tavi-api route "Audit a distributed lock for race conditions"
```

The model catalog exposes `name` and `display_name` for Tavi models. Clients can keep using the original transport IDs and `owned_by` values. Unknown IDs in reserved local namespaces return HTTP 404. Vendor-qualified IDs pass through unchanged.

## Client protocols

The default gateway URL is `http://127.0.0.1:8787`. Send a valid key in `Authorization: Bearer <key>` or `x-api-key` on every `/v1/*` request.

| Protocol | Endpoints |
| --- | --- |
| OpenAI Chat Completions | `POST /v1/chat/completions`, `GET /v1/models` |
| OpenAI Responses | `POST /v1/responses` |
| Anthropic Messages | `POST /v1/messages`, `POST /v1/messages/count_tokens` |

The Anthropic translator supports streaming thinking, text, and tool calls. It strips dynamic `x-anthropic-billing-header` lines from system prompts so the upstream can reuse its prefix cache.

### Claude Code

```bash
eval "$(tavi-api env claude-code)"
claude
```

```powershell
tavi-api env claude-code --shell powershell | Invoke-Expression
claude
```

### OpenAI SDK and editors

```bash
eval "$(tavi-api env openai)"
```

```powershell
tavi-api env openai --shell powershell | Invoke-Expression
```

## Configuration and upgrades

For a fresh installation, `tavi-api init` writes `~/.config/tavi-api/config.json` and a private `personal.key` in the same directory. The SQLite database defaults to `~/.local/share/tavi-api/tavi_api.db`. The gateway respects XDG directories and reuses an existing legacy installation in place when the new paths are absent.

Set environment variables in your shell or service using [`.env.example`](.env.example) as a reference. The `TAVI_API_*` variables take precedence over legacy variables and JSON settings. Use `TAVI_API_UPSTREAM_URL` to change the primary endpoint. Set `TAVI_API_SECONDARY_UPSTREAM_URL` for a separate Thread 1 and Dabl 1 router. Only set model overrides if your backend uses different tags.

## Keys and logs

```bash
tavi-api keys create vscode --rpm 60 --daily-tokens 2000000
tavi-api keys list
tavi-api keys revoke vscode
tavi-api init --rotate-key
tavi-api stats --hours 24
tavi-api logs --limit 20
```

Key rotation revokes the previous personal key. The database stores hashes, and the personal key file is readable only by its owner on POSIX systems. Existing keys continue to work until revoked.

## Deployment

- Keep the default loopback binding for local use. For private network access, configure TLS, `TAVI_API_ALLOWED_HOSTS`, per-key quotas, and upstream egress restrictions.
- Run a single worker per GPU. The gateway tracks request rates and in-flight token reservations in process memory. Queued requests follow key priority. Overload responses include `Retry-After`.
- The gateway limits request size and stream duration, rejects conflicting credentials, and blocks remote media URLs by default. See the [security policy](SECURITY.md) for deployment guidance and private reporting.

## Development

```bash
git clone https://github.com/mibuchik/tavi-api.git
cd tavi-api
python -m venv .venv
# Linux or macOS
source .venv/bin/activate
# On Windows PowerShell use .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
ruff check src tests
pytest -q
```

## License

Tavi API is licensed under the [GNU Affero General Public License v3.0 or later](LICENSE). If you modify Tavi API and make it accessible over a network, offer those users access to the Corresponding Source for your modified version under section 13.

[Aperfold model weights](https://huggingface.co/Aperfold) and the external `llama.cpp` runtime are distributed separately. See each model card and the runtime’s license for their terms.
