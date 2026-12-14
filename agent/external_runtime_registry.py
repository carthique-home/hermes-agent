"""External runtime provider registry.

Populated by plugins via :meth:`PluginContext.register_external_runtime_provider`; a profile selects one
with ``external_runtime.provider`` in its config.yaml (``agent/external_runtime_provider.py``). Scoped per
profile like every provider registry, so a multiplexed gateway resolves each profile's own plugins.
"""

from __future__ import annotations

import logging
from typing import Any, Mapping, Optional

from agent.external_runtime_provider import ExternalRuntimeProvider
from agent.provider_registry import ProviderRegistry, lower_key

logger = logging.getLogger(__name__)

#: ``agent.api_mode`` of an agent whose profile runs on an external external runtime.
EXTERNAL_RUNTIME_API_MODE = "external_runtime"

_registry: ProviderRegistry[ExternalRuntimeProvider] = ProviderRegistry(
    label="External runtime", provider_cls=ExternalRuntimeProvider, logger=logger, normalize=lower_key,
)
_registry.export(globals())


def runtime_section(config: Mapping[str, Any] | None) -> Optional[Mapping[str, Any]]:
    """The profile's ``external_runtime`` section when it names a provider, else None.

    A section that is present but malformed (not a mapping, no ``provider``) is still returned as a
    mapping with an empty provider, so the turn fails closed with a named error rather than quietly
    running Hermes's own loop for a profile that asked for a runtime."""
    if not isinstance(config, Mapping) or "external_runtime" not in config:
        return None
    section = config.get("external_runtime")
    if not isinstance(section, Mapping):
        return {"provider": ""}
    return section


def configured_provider_name(section: Mapping[str, Any]) -> str:
    raw = section.get("provider")
    return lower_key(raw) if isinstance(raw, str) else ""
