from __future__ import annotations

import time
from abc import ABC, abstractmethod
from typing import Dict, List
from urllib.parse import urlencode

from models import Medicine, PharmacyCatalog


class BasePharmacyScraper(ABC):
    def __init__(
        self,
        pharmacy_name: str,
        base_url: str,
        min_delay_sec: float = 0.05,
        max_pages: int = 5,
    ) -> None:
        self.pharmacy_name = pharmacy_name
        self.base_url = base_url.rstrip("/")
        self.min_delay_sec = min_delay_sec
        self.max_pages = max_pages
        self._last_request_ts: float = 0.0

    def _respect_rate_limit(self) -> None:
        elapsed = time.monotonic() - self._last_request_ts
        if elapsed < self.min_delay_sec:
            time.sleep(self.min_delay_sec - elapsed)
        self._last_request_ts = time.monotonic()

    def build_page_url(self, query: str, page: int) -> str:
        params = urlencode({"q": query, "page": page})
        return f"{self.base_url}/search?{params}"

    @abstractmethod
    def fetch_page_records(self, query: str, page: int) -> List[Dict]:
        """Retrieve raw item dictionaries for a single search page."""

    def parse_record(self, raw: Dict) -> Medicine:
        return Medicine(
            sku_id=str(raw["sku_id"]),
            brand_name=str(raw["brand_name"]),
            manufacturer=str(raw["manufacturer"]),
            pharmacy=self.pharmacy_name,
            raw_composition=str(raw["composition"]),
            mrp=float(raw["mrp"]),
            pack_size=int(raw.get("pack_size", 10)),
            therapeutic_class=str(raw.get("therapeutic_class", "General")),
            is_generic=bool(raw.get("is_generic", False)),
        )

    def crawl(self, queries: List[str]) -> PharmacyCatalog:
        catalog = PharmacyCatalog(pharmacy_name=self.pharmacy_name)
        for query in queries:
            for page in range(1, self.max_pages + 1):
                self._respect_rate_limit()
                _url = self.build_page_url(query, page)
                records = self.fetch_page_records(query, page)
                if not records:
                    break
                for rec in records:
                    catalog.add(self.parse_record(rec))
        return catalog


class SimulatedPharmacyScraper(BasePharmacyScraper):
    """Paginated mock catalog adapter for reproducible offline runs and benchmarks."""

    def __init__(
        self,
        pharmacy_name: str,
        pages_by_query: Dict[str, List[List[Dict]]],
        min_delay_sec: float = 0.01,
        max_pages: int = 5,
    ) -> None:
        super().__init__(
            pharmacy_name=pharmacy_name,
            base_url=f"https://{pharmacy_name.lower().replace(' ', '')}.example.com",
            min_delay_sec=min_delay_sec,
            max_pages=max_pages,
        )
        self.pages_by_query = pages_by_query

    def fetch_page_records(self, query: str, page: int) -> List[Dict]:
        pages = self.pages_by_query.get(query, [])
        if page - 1 < len(pages):
            return pages[page - 1]
        return []