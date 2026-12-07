"""Explicit source ownership for derived native and raster representations."""
from typing import Literal

RepresentationKind = Literal['solid_png', 'vector_custom', 'preserved_shell', 'table', 'chart']


class EntityLineage:
    def __init__(self):
        self.sources: dict[str, str] = {}
        self.kinds: dict[str, RepresentationKind] = {}

    def record(self, source_id: str, repr_id: str, kind: RepresentationKind):
        self.sources[repr_id] = source_id
        self.kinds[repr_id] = kind

    def source_for(self, repr_id: str) -> str:
        if repr_id in self.sources:
            return self.sources[repr_id]
        for prefix in ('va_solid_', 'svec-', 'shell_'):
            if repr_id.startswith(prefix):
                return repr_id[len(prefix):]
        return repr_id

    def reprs_for(self, source_id: str) -> set[str]:
        return {key for key, source in self.sources.items() if source == source_id}
