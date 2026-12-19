# Models, logins and keys

## The registry

`llm_critique/framework/models.yaml` maps each **alias** to a provider, a model ID, a key
variable and prices. Flows only ever name aliases.

| Alias | Provider | Model | $ in / out per 1M tokens | Runs via |
| --- | --- | --- | --- | --- |
| `opus` | anthropic | `claude-opus-5-5` | 4 / 20 | Claude Code login, or `ANTHROPIC_API_KEY` |
| `sonnet` | anthropic | `claude-sonnet-5-5` | 2 / 10 | Claude Code login, or `ANTHROPIC_API_KEY` |
| `haiku` | anthropic | `claude-haiku-5-5` | 0.10 / 0.50 (≤100K-token prompts) | Claude Code login, or `ANTHROPIC_API_KEY` |
| `opus-4-6`, `sonnet-4-6`, `haiku-4-5` | anthropic | pinned previous generation | 5/25, 3/15, 1/5 | as above |
| `gpt` | openai | `gpt-5.4` | 2.5 / 15 | Codex login, or `OPENAI_API_KEY` |
| `gemini-flash` | google | `gemini-2.5-flash` | 0.3 / 2.5 | `GOOGLE_API_KEY` |
| `grok` | openai_compatible | `grok-4.3` | 1.25 / 2.5 | `XAI_API_KEY` |
| `claude-code` | claude_code | whatever your Claude Code uses by default | 3 / 15 (for caps only) | Claude Code login |
| `codex` | codex | whatever your Codex uses by default | 2.5 / 15 (for caps only) | Codex login |
| `fake` | fake | offline stand-in | 0 | always |

Prices change, so check them before relying on cost numbers. A `null` price means unknown: runs
work, and the record marks the cost incomplete. Temperature is never sent to Anthropic models,
because the current API rejects it.

**Upgrading a model** is a one-line change of `api_id` (and the prices). When `opus`, `sonnet`
and `haiku` moved to the 5.5 family, every flow moved with them. Flows that must stay on a
specific version can use the pinned aliases.

## Using your own registry

To add a model without editing the package, copy the registry, add an entry, and pass it with
`--models`:

```bash
cp llm_critique/framework/models.yaml ~/.critique/models.yaml
cat >> ~/.critique/models.yaml <<'EOF'

  - alias: fable
    provider: anthropic
    api_id: claude-fable-5-2
    api_key_env: ANTHROPIC_API_KEY
    input_per_mtok: 8.0
    output_per_mtok: 40.0
    supports_temperature: false
    max_output_tokens: 4096
    description: Most capable Claude model
EOF
critique-flow --models ~/.critique/models.yaml run my-flow -f q.txt
```

`--models` **replaces** the built-in registry, so start from a copy. Flows saved to your library
that use the new alias only validate when you pass the same `--models`. The app and the skill
use the built-in registry unless told otherwise.

Per-run overrides without a new registry:

```bash
critique-flow run panel-vote -f q.txt --model sonnet              # every agent
critique-flow run panel-vote -f q.txt --agent-model chair=opus    # one agent
```

## Running on your Claude Code or Codex login

You don't need API keys for models your own tools already sign in to:

- **Claude models** (`opus`, `sonnet`, `haiku`, and the pinned aliases) run through `claude -p`
  when the `claude` command is installed, with `--model <api_id>`.
- **OpenAI models** (`gpt`) run through `codex exec` when the `codex` command is installed.
- **Everything else** needs its API key.

Each call runs the command with no tools, no MCP servers and no saved session, in an empty
temporary folder, with the persona as the system prompt and the prompt on stdin. Codex runs with
a read-only sandbox.

To run a whole flow on one login, whatever models it names:

```bash
critique-flow run design-debate -f q.txt --model claude-code
critique-flow run design-debate -f q.txt --model codex
```

All agents then share one vendor, so expect less independent dissent (see
[Reading a decision record](reading-results.md#agreement-on-one-model-is-correlated-evidence)).

`--route account|key|gateway|off` before the command does the same for one run.

| Variable | Effect |
| --- | --- |
| `CRITIQUE_ROUTE=account` (default) | Use the login when the command is installed, otherwise the key. |
| `CRITIQUE_ROUTE=key` | Use the key when set, otherwise the login. |
| `CRITIQUE_ROUTE=gateway` | Everything through your gateway (see [Through a gateway](#through-a-gateway-bifrost-litellm)). |
| `CRITIQUE_ROUTE=off` | Keys only. |
| `CRITIQUE_CLAUDE_BIN`, `CRITIQUE_CODEX_BIN` | Paths to the commands when they aren't on PATH. |
| `CRITIQUE_CLI_TIMEOUT` | Time limit per call in seconds (default 600). |

Calls on a login count against that plan's usage. The cost in the record is the API-equivalent
figure. The replay marks each outcome "via your Claude Code login" or "via your Codex login".

## API keys

Keys are read from your shell environment, then from these files, and the first value found for
a name wins:

1. the file or folder in `$CRITIQUE_KEYS`;
2. `~/.critique/keys.env`;
3. `~/dev-keys`, then `~/.dev-keys`;
4. `/dev-keys`.

Each can be a file of `NAME=value` lines (`export` and quotes are fine, `#` starts a comment), or
a folder of `.env` files or one-file-per-key (`ANTHROPIC_API_KEY` or `ANTHROPIC_API_KEY.txt`).
Only names ending in `_API_KEY`, or named in models.yaml, are loaded, so a keys file can't
change `PATH`. Keys loaded from files are not passed on to `claude` or `codex`, so those keep
using your login. `CRITIQUE_KEYS=off` turns keys files off.

### Keys kept in a vault

If your keys live in Vault, 1Password or a keychain, list a command per key in
`~/.critique/key-commands.yaml`:

```yaml
ANTHROPIC_API_KEY: vault kv get -field=api_key secret/llm/anthropic
OPENAI_API_KEY: op read op://Work/OpenAI/credential
GOOGLE_API_KEY: security find-generic-password -s gemini -w
```

A command runs only when a call needs its key, once per run, without a shell (so no pipes), with
a 30-second limit. Its output is never printed or saved, and a failing command reports only its
exit code. Only names ending in `_KEY` are read. `doctor` lists the names that have a command.

Never put keys in flows, commands or the app. The app never accepts keys from the browser.
`doctor` reports which keys files it read and which names it found, never the values.

## Through a gateway (Bifrost, LiteLLM...)

If your team reaches models through one OpenAI-compatible gateway, such as
[Bifrost](https://github.com/maximhq/bifrost), every model can go through it with the gateway's
key instead of a key per provider. The gateway is **off unless you choose it**.

```bash
critique-flow gateway --init --url https://bifrost.example.com/v1   # writes ~/.critique/gateway.yaml
critique-flow gateway                                                # what it serves, key ready?
critique-flow gateway --test haiku                                   # one short real call
critique-flow --route gateway run design-debate -f q.txt             # use it for this run
```

`gateway.yaml`:

| Field | Meaning |
| --- | --- |
| `url` | The gateway's OpenAI-compatible base URL. Calls go to `<url>/chat/completions`. For Bifrost, `https://<host>/v1`. |
| `key_env` | The variable holding its key (default `CRITIQUE_GATEWAY_KEY`). For Bifrost, a virtual key. |
| `key_cmd` | Or a command that prints the key: `vault kv get -field=virtual_key secret/llm/bifrost`. |
| `header` | How the key is sent: `authorization` (Bearer; default, works with Bifrost virtual keys), `x-bf-vk` (Bifrost's own header) or `x-api-key`. |
| `prefer` | `true` makes the gateway the default route. Default `false`: used only with `--route gateway` or `CRITIQUE_ROUTE=gateway`. |
| `prefixes` | How the gateway names each provider's models, as `<prefix>/<model id>`. Defaults: `anthropic`, `openai`, `gemini` (Google), `xai`. Use `bedrock` or `vertex` if that's how yours reaches a vendor. |
| `models` | Exact names for particular aliases, e.g. `sonnet: anthropic/claude-sonnet-5-5`; an empty value means the gateway doesn't serve it. |

For a quick try without a file, set `CRITIQUE_GATEWAY_URL` and `CRITIQUE_GATEWAY_KEY`. The
gateway needs no provider SDK: calls use Python's standard library, and respect `HTTPS_PROXY`.
`CRITIQUE_GATEWAY_TIMEOUT` sets the limit per call (default 600 seconds). The cost in the record
uses the registry's list prices; your gateway's own accounting is the real figure.

## What leaves your machine

Only the calls to the model providers, or the gateway, each agent is routed to. `estimate --json`
lists them as `sends_question_to` (a gateway shows as `gateway:<host>`). Runs, flows and history stay under `~/.critique`.
