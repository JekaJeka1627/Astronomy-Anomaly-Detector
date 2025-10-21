
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional

@dataclass
class ADSBClient:
    endpoint: Optional[str] = None
    api_key: Optional[str] = None
    enabled: bool = False

    def seen_aircraft(self, *args, **kwargs) -> bool:
        """Stub: Return False by default. Later, query ADS-B feed and match beacon cadence."""
        if not self.enabled or not self.endpoint:
            return False
        return False
