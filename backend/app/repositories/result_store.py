"""Bounded, thread-safe, in-memory store for recent inspections.

Designed for stateless free-tier hosting (Cloud Run): data lives only in the
process memory of one instance and is lost on restart or scale-to-zero.
Nothing is written to disk, so uploaded images are never persisted.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field

from backend.app.schemas.inspection import InspectionResponse


@dataclass
class InspectionRecord:
    result: InspectionResponse
    # Encoded images kept for the visualization / report endpoints.
    images: dict[str, tuple[bytes, str]] = field(default_factory=dict)  # kind -> (bytes, mime)


class ResultStore:
    def __init__(self, max_items: int = 50) -> None:
        if max_items < 1:
            raise ValueError("max_items must be >= 1")
        self.max_items = max_items
        self._items: OrderedDict[str, InspectionRecord] = OrderedDict()
        self._lock = threading.Lock()

    def put(self, record: InspectionRecord) -> None:
        key = record.result.inspection_id
        with self._lock:
            self._items[key] = record
            self._items.move_to_end(key)
            while len(self._items) > self.max_items:
                self._items.popitem(last=False)  # evict least recently used

    def get(self, inspection_id: str) -> InspectionRecord | None:
        with self._lock:
            record = self._items.get(inspection_id)
            if record is not None:
                self._items.move_to_end(inspection_id)
            return record

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)
