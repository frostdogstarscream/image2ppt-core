"""Explicit source ownership for derived native and raster representations."""
from typing import Literal
from collections.abc import KeysView

RepresentationKind = Literal['solid_png', 'vector_custom', 'preserved_shell', 'table', 'chart']


class EntityLineage:
    def __init__(self):
        self.sources: dict[str, str] = {}
        self.kinds: dict[str, RepresentationKind] = {}

    def record(self, source_id: str, repr_id: str, kind: RepresentationKind):
        if source_id == repr_id:
            return
        self.sources[repr_id] = source_id
        self.kinds[repr_id] = kind

    def _parent_for(self, repr_id: str) -> str:
        if repr_id in self.sources:
            return self.sources[repr_id]
        for prefix in ('va_solid_', 'svec-', 'shell_'):
            if repr_id.startswith(prefix):
                return repr_id[len(prefix):]
        return repr_id

    def source_for(self, repr_id: str) -> str:
        path = []
        positions = {}
        current = repr_id
        while current not in positions:
            positions[current] = len(path)
            path.append(current)
            parent = self._parent_for(current)
            if parent == current:
                return current
            current = parent
        # Malformed legacy cycles have one stable owner regardless of entry point.
        return min(path[positions[current]:])

    def ancestors_for(self, repr_id: str) -> list[str]:
        ancestors, visited = [], {repr_id}
        current = self._parent_for(repr_id)
        while current not in visited:
            visited.add(current)
            ancestors.append(current)
            current = self._parent_for(current)
        return ancestors

    def reprs_for(self, source_id: str) -> KeysView[str]:
        """Set-compatible descendants, iterated in registry insertion order."""
        return dict.fromkeys(key for key in self.sources
                             if source_id in self.ancestors_for(key)).keys()

    def released_sources(self, dropped, surviving) -> set[str]:
        """Release the entire lost chain only when no sibling replacement survives."""
        live_roots = {self.source_for(identity) for identity in surviving}
        return {ancestor for identity in dropped if self.source_for(identity) not in live_roots
                for ancestor in self.ancestors_for(identity)}
