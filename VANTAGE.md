# The `vantage` branch

This fork carries what Hermes needs to run on Vantage. `vantage` is its default branch; nothing here
is proposed upstream.

**Shape.** `vantage` = an upstream NousResearch/hermes-agent commit + a short series of commits on top,
each additive and self-contained. It is **rebased** onto upstream, never merged, so the series stays
readable as "what Vantage adds".

**Rebasing onto a new upstream**

```sh
git fetch upstream                          # https://github.com/NousResearch/hermes-agent.git
git rebase upstream/main vantage            # resolve, keeping each commit additive
scripts/run_tests.sh tests/agent/test_external_runtime.py tests/hermes_cli/test_plugin_context_explicit_registrars.py \
    tests/plugins/conformance/test_plugin_surface_conformance.py tests/bots \
    tests/hermes_cli/test_dashboard_auth_native_flow.py tests/hermes_cli/test_webapp_loopback_login.py \
    tests/gateway/test_api_server_runtime_mcp.py tests/hermes_cli/test_dashboard_peer_access.py \
    tests/hermes_cli/test_kanban_worker_model_preflight.py tests/hermes_cli/test_kanban_dispatch_claim_allowlist.py \
    tests/tools/test_delegation_profile_route.py
git push --force-with-lease origin vantage
```

Then pin the new commit in vantage-ci (`vantage-hermes/.gitlab-ci.yml`: `HERMES_REPO`, `HERMES_REVISION`)
and copy the toolchain pins from `pm/lock.json` into vantage-hermes's Dockerfile as usual.

**What the series adds**

| Commit | What |
|---|---|
| external runtimes | A provider kind (`register_external_runtime_provider`) and a per-profile `external_runtime` config section: a profile whose turns run on an external agent, while Hermes keeps the session, transcript, Bot Mode identity, streaming, approvals and interrupts. Vantage uses it to make each Vantage agent a Bot (vantage-hermes `hermes_vantage.runtime`). Design: vantage-hub `docs` / D25. |
| deployment global env | `HERMES_GLOBAL_ENV_PREFIXES` (launch-only): the deployment names its own process-global env prefixes, read from the launch environment by every served profile's `${VAR}`. Under multiplexing a profile reads only its own secrets, so a managed scope's refs to deployment settings (Vantage's model id, forwarder) stayed literal in every Bot profile. Strict prefixes only (an upper-case word and `_`); no user layer can set it. |
| session-token doors | `dashboard.session_token_auth.forwarded_prefixes`: on the gateway's Webapp behind the sign-in gate, the deployment session token works only on requests whose `X-Forwarded-Prefix` (set per door by the reverse proxy) is listed, so a token meant for a LAN-only route opens nothing through an internet one. One check, `webapp_sign_in.access_token_works_alone`, decides every carrier (bearer, `X-Hermes-Session-Token`, a socket's `?token=`); a list that cannot be read opens no door. Vantage uses it for the iOS app's Bot Mode (password or token only) on the LAN door. |
| native sign-in re-send | A repeat of a native sign-in's `/auth/callback` sends the app the SAME redirect again (its one-time code, never a new one) while the app has not redeemed that code, instead of only the "return to the app" page: the iOS app's sheet loads the callback again within seconds and the first answer's hop to the app's loopback is lost, so the app never got its code (upstream #147738's `native_code_issued`-then-nothing). Single use and PKCE-bound as before; once redeemed or expired, the page. |
| the runtime's agent, whole | An external runtime's turn carries everything both ways. Out to the person: the agent's thinking (`RuntimeHost.emit_reasoning`), its plan as the session's task list (`emit_plan`, the todo snapshot every surface renders), its tool input and output; and its questions through Hermes's own clarify card (`ask`: forms, sign-in links, Vantage Policy's grant options). In to the agent: the person's images (`RuntimeTurnRequest.user_content`), and this session's Hermes tools — memory, skills, clarify, delegation, kanban, messaging, the profile's MCP servers and connectors — as an MCP server it calls back while the turn runs (`hermes_tools()`, `agent/external_runtime_tools.py`, `POST /v1/runtime/mcp`; each call through `invoke_tool`, so the same approval gate and hooks as a native tool call, on the turn's own context). A stable per-session token; a turn in a process without the API server (a managed worker: a kanban card) serves its tools on loopback and the API server forwards. The Webapp's peer door admits it under a new scope, `agents:runtime`, for the pass holder's session token only. |
| the rest of a native turn | A runtime turn keeps what a native one does around the model. `RuntimeTurnRequest.context`: the persona (SOUL.md), skills index, memory and user profile, from the native prompt's own builders, for a fresh external session. `RuntimeHost.take_steer()`: the person's `/steer`, taken mid-turn; one never taken is handed back as the next turn (`pending_steer`), as at the native turn end. After the turn the finalizer's work runs: external memory sync, the title follow-up, and — where the provider sets `background_review` — the memory/skill review fork. Detached forks (review, `/btw`) never bind the runtime and run on the profile's own model (`model_api_mode`, used by `_current_main_runtime`). |
| runtime profiles take cards | A profile whose turns run on an external runtime needs no model of its own: kanban's preflight and launch policy (`task_model`) and a delegation profile route (`_profile_route`) no longer refuse it. And `kanban.dispatch_profiles` takes globs (`v-*`), for a set of profiles a plugin creates as it goes. |
| reasoning-effort vocabulary | `providers.<name>.reasoning_efforts`: one endpoint's effort levels for every model it serves (a base model and per-person LoRA adapters whose ids config cannot list); a model's own list still wins. And vLLM's chat-template rejection (`unsupported reasoning_effort value: …, expected one of (…)`) clamps to the nearest listed level like llama-server's, instead of dropping the effort — which left Qwen4 thinking unbounded (a runaway reply, found live). |
