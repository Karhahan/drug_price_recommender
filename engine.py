from __future__ import annotations

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from models import Medicine


class SubstitutionEngine:
    def __init__(self, df: pd.DataFrame) -> None:
        self.df = df.copy()
        if not self.df.empty:
            self.df["price_per_mg"] = pd.to_numeric(self.df["price_per_mg"], errors="coerce")
            self.df["mrp"] = pd.to_numeric(self.df["mrp"], errors="coerce")
            self._grouped: Dict[str, pd.DataFrame] = {
                salt_hash: grp.sort_values("price_per_mg", ascending=True).reset_index(drop=True)
                for salt_hash, grp in self.df.groupby("salt_hash", sort=False)
            }
        else:
            self._grouped = {}

    def build_price_variance_matrix(self, salt_hash: str) -> Tuple[List[str], np.ndarray, np.ndarray]:
        """
        Returns (sku_ids, diff_matrix_price_per_mg, pct_savings_matrix)
        where entry [i, j] = ((price_per_mg[i] - price_per_mg[j]) / price_per_mg[i]) * 100.
        """
        grp = self._grouped.get(salt_hash)
        if grp is None or grp.empty:
            return [], np.empty((0, 0)), np.empty((0, 0))

        skus = grp["sku_id"].tolist()
        ppm = grp["price_per_mg"].to_numpy(dtype=np.float64)[:, None]  # column (N, 1)
        ppm_row = ppm.T  # row (1, N)

        diff_matrix = ppm - ppm_row
        with np.errstate(divide="ignore", invalid="ignore"):
            savings_matrix = np.where(ppm > 0, ((ppm - ppm_row) / ppm) * 100.0, 0.0)

        return skus, diff_matrix, savings_matrix

    def recommend_substitutes(
        self,
        sku_id: str,
        top_k: int = 5,
        prefer_generic: bool = True,
    ) -> pd.DataFrame:
        row_match = self.df[self.df["sku_id"] == sku_id]
        if row_match.empty:
            return pd.DataFrame()

        target = row_match.iloc[0]
        grp = self._grouped.get(target["salt_hash"], pd.DataFrame())
        if grp.empty:
            return pd.DataFrame()

        candidates = grp[grp["sku_id"] != sku_id].copy()
        if prefer_generic and "is_generic" in candidates.columns:
            gen_only = candidates[candidates["is_generic"] == True]  # noqa: E712
            if not gen_only.empty:
                candidates = gen_only

        target_mrp = float(target["mrp"])
        target_ppm = float(target["price_per_mg"])

        candidates["savings_vs_target_pct"] = np.where(
            target_mrp > 0,
            ((target_mrp - candidates["mrp"]) / target_mrp) * 100.0,
            0.0,
        )
        candidates["ppm_diff"] = target_ppm - candidates["price_per_mg"]

        cols = [
            "sku_id",
            "brand_name",
            "manufacturer",
            "pharmacy",
            "is_generic",
            "mrp",
            "price_per_mg",
            "savings_vs_target_pct",
        ]
        return candidates.sort_values("price_per_mg", ascending=True)[cols].head(top_k).reset_index(drop=True)

    def evaluate_metrics(
        self,
        medicines: List[Medicine],
        ground_truth_pairs: Optional[List[Tuple[str, str]]] = None,
    ) -> Dict[str, float]:
        total_skus = len(medicines)
        if total_skus == 0 or self.df.empty:
            return {
                "salt_normalization_accuracy_pct": 0.0,
                "avg_potential_savings_pct": 0.0,
                "cross_catalog_match_recall_pct": 0.0,
                "unit_price_dispersion_cv": 0.0,
                "catalog_deduplication_rate_pct": 0.0,
                "query_lookup_time_ms": 0.0,
            }

        # 1. Salt Normalization Accuracy (%)
        parsed_ok = sum(1 for m in medicines if len(m.ingredients) > 0)
        salt_norm_acc = (parsed_ok / total_skus) * 100.0

        # 2. Average Potential Savings (%) across branded SKUs with cheaper alternatives
        savings_list: List[float] = []
        branded_df = self.df[self.df["is_generic"] == False]  # noqa: E712
        for _, b_row in branded_df.iterrows():
            grp = self._grouped.get(b_row["salt_hash"])
            if grp is not None and not grp.empty:
                cheapest_mrp = float(grp["mrp"].min())
                b_mrp = float(b_row["mrp"])
                if b_mrp > 0 and cheapest_mrp < b_mrp:
                    savings_list.append(((b_mrp - cheapest_mrp) / b_mrp) * 100.0)
        avg_savings = float(np.mean(savings_list)) if savings_list else 0.0

        # 3. Cross-Catalog Match Recall (%)
        if ground_truth_pairs:
            matched = 0
            for sku_a, sku_b in ground_truth_pairs:
                r_a = self.df[self.df["sku_id"] == sku_a]
                r_b = self.df[self.df["sku_id"] == sku_b]
                if not r_a.empty and not r_b.empty:
                    if r_a.iloc[0]["salt_hash"] == r_b.iloc[0]["salt_hash"]:
                        matched += 1
            recall_pct = (matched / len(ground_truth_pairs)) * 100.0
        else:
            recall_pct = 100.0

        # 4. Unit Price Dispersion (CV = StdDev / Mean of price_per_mg)
        ppm_arr = self.df["price_per_mg"].to_numpy(dtype=np.float64)
        mean_ppm = float(np.mean(ppm_arr))
        std_ppm = float(np.std(ppm_arr, ddof=0))
        cv_dispersion = (std_ppm / mean_ppm) if mean_ppm > 0 else 0.0

        # 5. Catalog Deduplication Rate (%) = (Unique Canonical Drugs / Total Scraped Listings) * 100
        unique_canonical = self.df["salt_hash"].nunique()
        dedup_rate = (unique_canonical / len(self.df)) * 100.0

        # 6. Query Lookup Time (ms) averaged over SKUs
        sample_skus = self.df["sku_id"].tolist()[:25]
        latencies_ms: List[float] = []
        for sid in sample_skus:
            t0 = time.perf_counter()
            self.recommend_substitutes(sid, top_k=5)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        lookup_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0

        return {
            "salt_normalization_accuracy_pct": round(salt_norm_acc, 2),
            "avg_potential_savings_pct": round(avg_savings, 2),
            "cross_catalog_match_recall_pct": round(recall_pct, 2),
            "unit_price_dispersion_cv": round(cv_dispersion, 4),
            "catalog_deduplication_rate_pct": round(dedup_rate, 2),
            "query_lookup_time_ms": round(lookup_ms, 3),
        }