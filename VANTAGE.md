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
    tests/hermes_cli/test_dashboard_auth_native_flow.py tests/hermes_cli/test_webapp_loopback_login.py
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
| reasoning-effort vocabulary | `providers.<name>.reasoning_efforts`: one endpoint's effort levels for every model it serves (a base model and per-person LoRA adapters whose ids config cannot list); a model's own list still wins. And vLLM's chat-template rejection (`unsupported reasoning_effort value: …, expected one of (…)`) clamps to the nearest listed level like llama-server's, instead of dropping the effort — which left Qwen4 thinking unbounded (a runaway reply, found live). |
