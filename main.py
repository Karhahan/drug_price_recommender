from __future__ import annotations

from crawler import SimulatedPharmacyScraper
from engine import SubstitutionEngine
from models import Medicine, PharmacyCatalog
from repository import DrugMasterStore


def build_sample_scrapers() -> list[SimulatedPharmacyScraper]:
    pharm_a_pages = {
        "fever": [
            [
                {
                    "sku_id": "PA-101",
                    "brand_name": "DoloPlus",
                    "manufacturer": "Apex Pharma",
                    "composition": "Paracetamol 500mg + Caffeine 30mg",
                    "mrp": 68.0,
                    "pack_size": 15,
                    "therapeutic_class": "Analgesic",
                    "is_generic": False,
                },
                {
                    "sku_id": "PA-102",
                    "brand_name": "GenParaCaf",
                    "manufacturer": "JanAushadhi Labs",
                    "composition": "Caffeine 30 mg + Acetaminophen 500 mg",
                    "mrp": 24.0,
                    "pack_size": 15,
                    "therapeutic_class": "Analgesic",
                    "is_generic": True,
                },
            ],
            [],
        ],
        "diabetes": [
            [
                {
                    "sku_id": "PA-103",
                    "brand_name": "GlucoNorm-M",
                    "manufacturer": "BrandCorp",
                    "composition": "Glimepiride 2mg + Metformin 500mg",
                    "mrp": 195.0,
                    "pack_size": 15,
                    "therapeutic_class": "Antidiabetic",
                    "is_generic": False,
                }
            ],
            [],
        ],
    }

    pharm_b_pages = {
        "fever": [
            [
                {
                    "sku_id": "PB-201",
                    "brand_name": "DoloPlus",
                    "manufacturer": "Apex Pharma",
                    "composition": "Paracetamol 500 mg + Caffeine 30 mg",
                    "mrp": 70.0,
                    "pack_size": 15,
                    "therapeutic_class": "Analgesic",
                    "is_generic": False,
                },
                {
                    "sku_id": "PB-202",
                    "brand_name": "CareGeneric PC",
                    "manufacturer": "MediCare Generic",
                    "composition": "Paracetamol 500mg + Caffeine 30mg",
                    "mrp": 28.0,
                    "pack_size": 15,
                    "therapeutic_class": "Analgesic",
                    "is_generic": True,
                },
            ],
            [],
        ],
        "diabetes": [
            [
                {
                    "sku_id": "PB-203",
                    "brand_name": "MetGlime Generic",
                    "manufacturer": "GenericLife",
                    "composition": "Metformin 500mg + Glimepiride 2mg",
                    "mrp": 62.0,
                    "pack_size": 15,
                    "therapeutic_class": "Antidiabetic",
                    "is_generic": True,
                }
            ],
            [],
        ],
    }

    return [
        SimulatedPharmacyScraper("PharmaCare", pharm_a_pages, min_delay_sec=0.01),
        SimulatedPharmacyScraper("MedPlusDirect", pharm_b_pages, min_delay_sec=0.01),
    ]


def main() -> None:
    scrapers = build_sample_scrapers()
    combined = PharmacyCatalog(pharmacy_name="CombinedMaster")

    for scraper in scrapers:
        cat = scraper.crawl(["fever", "diabetes"])
        combined.extend(cat.medicines)

    store = DrugMasterStore(storage_dir="data/snapshots")
    snapshot_meta = store.save_snapshot(combined.medicines)
    df = store.to_dataframe(combined.medicines)

    engine = SubstitutionEngine(df)

    # Demonstrate custom __eq__ and __lt__ on Medicine
    med_brand = combined.medicines[0]   # PA-101
    med_gen = combined.medicines[1]     # PA-102
    print(f"Same composition (__eq__): {med_brand == med_gen}")
    print(f"Generic cheaper per mg (__lt__): {med_gen < med_brand}")

    # Recommend generic substitutes for branded PA-101
    recs = engine.recommend_substitutes("PA-101", top_k=5)
    print("\nTop Generic Substitutes for PA-101:")
    print(recs.to_string(index=False))

    # Price-per-mg savings matrix for PA-101's salt hash
    skus, _, savings_mat = engine.build_price_variance_matrix(med_brand.salt_hash)
    print(f"\nSavings Matrix (% saved when switching row -> col) for {skus}:")
    print(savings_mat.round(1))

    # Evaluate all 6 core metrics
    ground_truth = [("PA-101", "PA-102"), ("PA-101", "PB-202"), ("PA-103", "PB-203")]
    metrics = engine.evaluate_metrics(combined.medicines, ground_truth_pairs=ground_truth)
    print("\nEvaluation Metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print(f"\nSaved snapshot: {snapshot_meta}")


if __name__ == "__main__":
    main()
