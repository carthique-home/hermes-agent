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
    tests/plugins/conformance/test_plugin_surface_conformance.py tests/bots
git push --force-with-lease origin vantage
```

Then pin the new commit in vantage-ci (`vantage-hermes/.gitlab-ci.yml`: `HERMES_REPO`, `HERMES_REVISION`)
and copy the toolchain pins from `pm/lock.json` into vantage-hermes's Dockerfile as usual.

**What the series adds**

| Commit | What |
|---|---|
| external runtimes | A provider kind (`register_external_runtime_provider`) and a per-profile `external_runtime` config section: a profile whose turns run on an external agent, while Hermes keeps the session, transcript, Bot Mode identity, streaming, approvals and interrupts. Vantage uses it to make each Vantage agent a Bot (vantage-hermes `hermes_vantage.runtime`). Design: vantage-hub `docs` / D25. |
| reasoning-effort vocabulary | `providers.<name>.reasoning_efforts`: one endpoint's effort levels for every model it serves (a base model and per-person LoRA adapters whose ids config cannot list); a model's own list still wins. And vLLM's chat-template rejection (`unsupported reasoning_effort value: …, expected one of (…)`) clamps to the nearest listed level like llama-server's, instead of dropping the effort — which left Qwen4 thinking unbounded (a runaway reply, found live). |
