from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple


SALT_ALIASES = {
    "acetaminophen": "paracetamol",
    "paracetamol": "paracetamol",
    "ibuprofen": "ibuprofen",
    "caffeine": "caffeine",
    "amoxicillin": "amoxicillin",
    "clavulanate": "clavulanic acid",
    "clavulanic acid": "clavulanic acid",
    "atorvastatin": "atorvastatin",
    "metformin": "metformin",
    "glimepiride": "glimepiride",
}

UNIT_TO_MG = {
    "mg": 1.0,
    "g": 1000.0,
    "mcg": 0.001,
}


@dataclass(frozen=True)
class ActiveIngredient:
    name: str
    dosage_mg: float

    def __post_init__(self) -> None:
        clean_name = SALT_ALIASES.get(self.name.strip().lower(), self.name.strip().lower())
        object.__setattr__(self, "name", clean_name)
        object.__setattr__(self, "dosage_mg", round(float(self.dosage_mg), 4))

    def canonical_tuple(self) -> Tuple[str, float]:
        return (self.name, self.dosage_mg)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ActiveIngredient):
            return NotImplemented
        return self.name == other.name and abs(self.dosage_mg - other.dosage_mg) < 1e-6

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, ActiveIngredient):
            return NotImplemented
        if self.name != other.name:
            return self.name < other.name
        return self.dosage_mg < other.dosage_mg

    def __str__(self) -> str:
        return f"{self.name.title()} {self.dosage_mg:g}mg"


class SaltParser:
    """Multi-group regex parser for single and multi-salt drug compositions."""

    # Matches e.g. "Paracetamol 500 mg", "Amoxicillin 500mg", "Caffeine 30.5 mg"
    PAIR_PATTERN = re.compile(
        r"(?P<salt>[A-Za-z][A-Za-z\s\-]{1,35}?)\s*(?P<dose>\d+(?:\.\d+)?)\s*(?P<unit>mg|g|mcg)\b",
        re.IGNORECASE,
    )

    @classmethod
    def parse(cls, composition_str: str) -> List[ActiveIngredient]:
        if not composition_str:
            return []

        ingredients: List[ActiveIngredient] = []
        for match in cls.PAIR_PATTERN.finditer(composition_str):
            raw_salt = match.group("salt")
            # Strip leading separators like "+", "/", ","
            raw_salt = re.sub(r"^[\s\+\/,;]+", "", raw_salt).strip()
            dose = float(match.group("dose"))
            unit = match.group("unit").lower()
            dose_mg = dose * UNIT_TO_MG.get(unit, 1.0)
            if raw_salt:
                ingredients.append(ActiveIngredient(name=raw_salt, dosage_mg=dose_mg))

        return sorted(ingredients)


@dataclass
class Medicine:
    sku_id: str
    brand_name: str
    manufacturer: str
    pharmacy: str
    raw_composition: str
    mrp: float
    pack_size: int = 10
    therapeutic_class: str = "General"
    is_generic: bool = False
    ingredients: List[ActiveIngredient] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.ingredients:
            self.ingredients = SaltParser.parse(self.raw_composition)
        else:
            self.ingredients = sorted(self.ingredients)

    @property
    def total_mg_per_unit(self) -> float:
        total = sum(ing.dosage_mg for ing in self.ingredients)
        return total if total > 0 else 1.0

    @property
    def price_per_mg(self) -> float:
        unit_price = self.mrp / max(self.pack_size, 1)
        return unit_price / self.total_mg_per_unit

    @property
    def salt_signature(self) -> str:
        """Canonical string representation of sorted active ingredients."""
        if not self.ingredients:
            return f"UNPARSED::{self.raw_composition.strip().lower()}"
        return " + ".join(f"{ing.name}:{ing.dosage_mg:g}mg" for ing in self.ingredients)

    @property
    def salt_hash(self) -> str:
        """Deterministic SHA-256 hash for grouping identical compositions."""
        return hashlib.sha256(self.salt_signature.encode("utf-8")).hexdigest()[:16]

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Medicine):
            return NotImplemented
        return self.ingredients == other.ingredients

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Medicine):
            return NotImplemented
        return self.price_per_mg < other.price_per_mg


@dataclass
class PharmacyCatalog:
    pharmacy_name: str
    medicines: List[Medicine] = field(default_factory=list)

    def add(self, medicine: Medicine) -> None:
        self.medicines.append(medicine)

    def extend(self, items: Iterable[Medicine]) -> None:
        self.medicines.extend(items)

    def find_substitutes(self, target: Medicine, top_k: int = 5) -> List[Medicine]:
        matches = [m for m in self.medicines if m == target and m.sku_id != target.sku_id]
        return sorted(matches)[:top_k]

    def __len__(self) -> int:
        return len(self.medicines)