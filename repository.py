from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import List

import pandas as pd

from models import Medicine


class DrugMasterStore:
    def __init__(self, storage_dir: str | Path = "data/snapshots") -> None:
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

    def _next_version_number(self) -> int:
        existing = sorted(self.storage_dir.glob("v*_*.json"))
        if not existing:
            return 1
        last_stem = existing[-1].stem  # e.g. v0001_20261208T215800
        num_part = last_stem.split("_")[0].lstrip("v")
        return int(num_part) + 1 if num_part.isdigit() else len(existing) + 1

    def to_dataframe(self, medicines: List[Medicine]) -> pd.DataFrame:
        rows = []
        for med in medicines:
            rows.append(
                {
                    "sku_id": med.sku_id,
                    "brand_name": med.brand_name,
                    "manufacturer": med.manufacturer,
                    "pharmacy": med.pharmacy,
                    "therapeutic_class": med.therapeutic_class,
                    "is_generic": med.is_generic,
                    "raw_composition": med.raw_composition,
                    "salt_signature": med.salt_signature,
                    "salt_hash": med.salt_hash,
                    "ingredient_count": len(med.ingredients),
                    "total_mg_per_unit": med.total_mg_per_unit,
                    "pack_size": med.pack_size,
                    "mrp": med.mrp,
                    "unit_price": med.mrp / max(med.pack_size, 1),
                    "price_per_mg": med.price_per_mg,
                }
            )
        return pd.DataFrame(rows)

    def save_snapshot(self, medicines: List[Medicine]) -> dict:
        version_num = self._next_version_number()
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        tag = f"v{version_num:04d}_{ts}"

        json_path = self.storage_dir / f"{tag}.json"
        csv_path = self.storage_dir / f"{tag}.csv"
        latest_json = self.storage_dir / "latest.json"
        latest_csv = self.storage_dir / "latest.csv"

        payload = [
            {
                **asdict(med),
                "salt_signature": med.salt_signature,
                "salt_hash": med.salt_hash,
                "price_per_mg": med.price_per_mg,
            }
            for med in medicines
        ]

        json_text = json.dumps(payload, indent=2)
        json_path.write_text(json_text, encoding="utf-8")
        latest_json.write_text(json_text, encoding="utf-8")

        df = self.to_dataframe(medicines)
        df.to_csv(csv_path, index=False)
        df.to_csv(latest_csv, index=False)

        return {"version": tag, "json_path": str(json_path), "csv_path": str(csv_path)}