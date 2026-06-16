#!/usr/bin/env python3
"""
Degradation Rate v2 + Domain Transfer Ratio (IP-Bench v2 spec 6.1 / 6.3).

v1's Degradation Rate averaged across incommensurable VBench dimensions, which
reviewer fZGw correctly flagged. v2 reports DR PER DIMENSION and never averages
across scales.

  DR_d = (score_orig_d - score_protected_d) / score_orig_d     (per dimension d)

Higher DR_d = stronger protection (more degradation) on that dimension.

Domain Transfer Ratio (spec 6.3) measures over-fitting to a method's home domain:

  DTR_d(target) = DR_d(target) / DR_d(home)

  ~1.0  -> protection transfers well to the target domain
  <<1.0 -> protection over-fits its home domain
"""

from typing import Dict

VBENCH_DIMS = ["subject_consistency", "motion_smoothness",
               "aesthetic_quality", "imaging_quality"]


def degradation_rate(orig: Dict[str, float], protected: Dict[str, float],
                     eps: float = 1e-8) -> Dict[str, float]:
    """Per-dimension DR from original vs protected VBench scores. No averaging."""
    out = {}
    for d in orig:
        if d not in protected:
            continue
        denom = orig[d] if abs(orig[d]) > eps else eps
        out[d] = (orig[d] - protected[d]) / denom
    return out


def domain_transfer_ratio(dr_home: Dict[str, float], dr_target: Dict[str, float],
                          eps: float = 1e-8) -> Dict[str, float]:
    """Per-dimension DTR = DR(target)/DR(home). Computed only where both exist."""
    out = {}
    for d in dr_home:
        if d not in dr_target:
            continue
        denom = dr_home[d] if abs(dr_home[d]) > eps else eps
        out[d] = dr_target[d] / denom
    return out


def build_report(scores: Dict[str, Dict[str, Dict[str, float]]],
                 home_subset: Dict[str, str]) -> Dict:
    """Assemble a per-dimension DR + DTR report across the cross-domain matrix.

    Args:
        scores: {method: {subset: {"orig": {dim: s}, "protected": {dim: s}}}}
        home_subset: {method: home_subset_name}  (None/absent => no DTR baseline)
    Returns:
        {method: {subset: {"dr": {dim: ...}, "dtr": {dim: ...} | None}}}
    """
    report = {}
    for method, by_subset in scores.items():
        report[method] = {}
        # first pass: DR per subset
        dr_by_subset = {}
        for subset, pair in by_subset.items():
            dr_by_subset[subset] = degradation_rate(pair["orig"], pair["protected"])
        home = home_subset.get(method)
        dr_home = dr_by_subset.get(home) if home else None
        # second pass: attach DTR vs home
        for subset, dr in dr_by_subset.items():
            entry = {"dr": dr, "dtr": None}
            if dr_home is not None and subset != home:
                entry["dtr"] = domain_transfer_ratio(dr_home, dr)
            report[method][subset] = entry
    return report
