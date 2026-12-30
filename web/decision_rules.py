"""Pure-Python rough-set & interpretable decision rule induction.

Supports:
  - lem2:       Grzymala-Busse LEM2 local minimal covering (discretized)
  - covering:   Sequential Covering greedy specialization (discretized)
  - exhaustive: Minimal consistent rules by length (strict limits: <=15 attrs, <=1000 rows)
  - dtree:      Decision Tree root-to-leaf numeric IF-THEN rules (no discretization)
  - mlem2:      Modified LEM2 using numeric cut-point half-intervals (no discretization)
  - granule:    c-Granule epsilon-interval rules (unique to Granula Web)
"""

from __future__ import annotations

import itertools
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

MAX_EXHAUSTIVE_ATTRS = 15
MAX_EXHAUSTIVE_ROWS = 1000
DEFAULT_EXHAUSTIVE_TIMEOUT = 8.0
DEFAULT_MAX_RULES = 2000
GRANULE_EPS = 0.15

ALL_RULE_METHODS = ("lem2", "covering", "exhaustive", "dtree", "mlem2", "granule")


def _fit_discretizer(
    train_df: pd.DataFrame,
    bins: int = 5,
    max_unique_before_bin: int = 12,
) -> Dict[str, Any]:
    bins = max(2, min(10, int(bins)))
    attrs = [str(c) for c in train_df.columns[:-1]]
    dec = str(train_df.columns[-1])
    edges_map: Dict[str, np.ndarray] = {}
    medians: Dict[str, float] = {}
    for col in train_df.columns[:-1]:
        cname = str(col)
        s = train_df[col]
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() >= 0.85 and num.nunique(dropna=True) > max_unique_before_bin:
            med = float(num.median()) if num.notna().any() else 0.0
            filled = num.fillna(med)
            mn, mx = float(filled.min()), float(filled.max())
            if mx > mn:
                edges = np.linspace(mn, mx, bins + 1)
                edges[0] = -np.inf
                edges[-1] = np.inf
                edges_map[cname] = edges
                medians[cname] = med
    return {"mode": "discrete", "attrs": attrs, "dec": dec, "bins": bins, "edges_map": edges_map, "medians": medians}


def _apply_discretizer(df: pd.DataFrame, spec: Dict[str, Any]) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    col_map = {str(c): c for c in df.columns}
    for cname in spec["attrs"]:
        s = df[col_map[cname]] if cname in col_map else pd.Series(["?"] * len(df), index=df.index)
        if cname in spec["edges_map"]:
            num = pd.to_numeric(s, errors="coerce").fillna(spec["medians"][cname])
            b = np.digitize(num.values.astype(float), spec["edges_map"][cname], right=False) - 1
            b = np.clip(b, 0, spec["bins"] - 1)
            out[cname] = [f"bin_{int(v)}" for v in b]
        else:
            out[cname] = s.fillna("?").astype(str)
    dec_name = spec["dec"]
    out[dec_name] = (df[col_map[dec_name]] if dec_name in col_map else df.iloc[:, -1]).fillna("?").astype(str)
    return out


def _fit_numeric_spec(train_df: pd.DataFrame, scale: bool = False) -> Dict[str, Any]:
    attrs = [str(c) for c in train_df.columns[:-1]]
    dec = str(train_df.columns[-1])
    cat_maps: Dict[str, Dict[str, int]] = {}
    medians: Dict[str, float] = {}
    mins: Dict[str, float] = {}
    spans: Dict[str, float] = {}
    for col in train_df.columns[:-1]:
        cname = str(col)
        s = train_df[col]
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() >= 0.85:
            med = float(num.median()) if num.notna().any() else 0.0
            vals = num.fillna(med).values.astype(float)
            medians[cname] = med
            if scale:
                mn, mx = float(vals.min()), float(vals.max())
                mins[cname] = mn
                spans[cname] = (mx - mn) if mx > mn else 1.0
        else:
            uniques = sorted(s.fillna("?").astype(str).unique().tolist())
            cat_maps[cname] = {v: i for i, v in enumerate(uniques)}
            medians[cname] = 0.0
            if scale:
                mins[cname] = 0.0
                spans[cname] = float(max(1, len(uniques) - 1))
    return {
        "mode": "scaled" if scale else "numeric",
        "attrs": attrs,
        "dec": dec,
        "cat_maps": cat_maps,
        "medians": medians,
        "mins": mins,
        "spans": spans,
    }


def _apply_numeric_spec(df: pd.DataFrame, spec: Dict[str, Any]) -> np.ndarray:
    col_map = {str(c): c for c in df.columns}
    X = np.zeros((len(df), len(spec["attrs"])), dtype=np.float64)
    for j, cname in enumerate(spec["attrs"]):
        if cname not in col_map:
            continue
        s = df[col_map[cname]]
        if cname in spec["cat_maps"]:
            mp = spec["cat_maps"][cname]
            vals = np.array([mp.get(str(v), -1) for v in s.fillna("?").astype(str)], dtype=np.float64)
        else:
            vals = pd.to_numeric(s, errors="coerce").fillna(spec["medians"][cname]).values.astype(np.float64)
        if spec["mode"] == "scaled":
            vals = (vals - spec["mins"][cname]) / spec["spans"][cname]
        X[:, j] = vals
    return X


def discretize_for_rules(
    df: pd.DataFrame,
    bins: int = 5,
    max_unique_before_bin: int = 12,
) -> Tuple[pd.DataFrame, List[str], str, List[str]]:
    bins = max(2, min(10, int(bins)))
    attrs = [str(c) for c in df.columns[:-1]]
    dec = str(df.columns[-1])
    out = pd.DataFrame(index=df.index)
    discretized_cols: List[str] = []
    for col in df.columns[:-1]:
        cname = str(col)
        s = df[col]
        num = pd.to_numeric(s, errors="coerce")
        if num.notna().mean() >= 0.85 and num.nunique(dropna=True) > max_unique_before_bin:
            filled = num.fillna(num.median() if num.notna().any() else 0.0)
            try:
                out[cname] = pd.cut(filled, bins=bins, duplicates="drop").astype(str)
                discretized_cols.append(cname)
                continue
            except Exception:
                pass
        out[cname] = s.fillna("?").astype(str)
    out[dec] = df.iloc[:, -1].fillna("?").astype(str)
    return out, attrs, dec, discretized_cols


def _compute_lower_approximations(X_int: np.ndarray, y_int: np.ndarray, n_classes: int):
    eq_classes: Dict[tuple, List[int]] = {}
    for idx in range(len(X_int)):
        eq_classes.setdefault(tuple(X_int[idx].tolist()), []).append(idx)
    lower: Dict[int, set] = {c: set() for c in range(n_classes)}
    pos_size = 0
    for members in eq_classes.values():
        labels = {int(y_int[i]) for i in members}
        if len(labels) == 1:
            c = next(iter(labels))
            lower[c].update(members)
            pos_size += len(members)
    return lower, pos_size, round(pos_size / max(1, len(X_int)), 4)


def _encode_table(disc_df: pd.DataFrame, attrs: List[str], dec: str):
    X_int = np.empty((len(disc_df), len(attrs)), dtype=np.int32)
    val_names: List[List[str]] = []
    for j, a in enumerate(attrs):
        codes, uniques = pd.factorize(disc_df[a], sort=True)
        X_int[:, j] = codes
        val_names.append([str(u) for u in uniques])
    y_codes, y_uniques = pd.factorize(disc_df[dec], sort=True)
    return X_int, y_codes.astype(np.int32), val_names, [str(u) for u in y_uniques]


def _format_rule(conds, cls_idx, attrs, val_names, class_names, support, total_match, class_size):
    cond_strs = [f"({attrs[j]} = {val_names[j][v]})" for j, v in sorted(conds)]
    dec_name = class_names[cls_idx]
    lhs = " AND ".join(cond_strs) if cond_strs else "TRUE"
    return {
        "conditions": [{"attribute": attrs[j], "op": "=", "value": val_names[j][v]} for j, v in sorted(conds)],
        "decision": dec_name,
        "text": f"IF {lhs} THEN class = {dec_name}",
        "support": int(support),
        "matched": int(total_match),
        "confidence": round(float(support / max(1, total_match)), 4),
        "coverage": round(float(support / max(1, class_size)), 4),
        "length": len(conds),
    }


def _match_mask(X_int: np.ndarray, conds: List[Tuple[int, int]]) -> np.ndarray:
    mask = np.ones(len(X_int), dtype=bool)
    for j, v in conds:
        mask &= (X_int[:, j] == v)
    return mask


def _run_lem2(X_int, y_int, attrs, val_names, class_names, lower, max_rules=DEFAULT_MAX_RULES, timeout_s=15.0):
    t0 = time.monotonic()
    rules, truncated, reason = [], False, ""
    n_rows, n_attrs = X_int.shape
    selectors = []
    for j in range(n_attrs):
        for v in range(len(val_names[j])):
            idx_arr = np.flatnonzero(X_int[:, j] == v)
            if len(idx_arr) > 0:
                selectors.append((j, v, idx_arr))
    for c in range(len(class_names)):
        B = sorted(lower[c])
        if not B:
            continue
        cls_size = int((y_int == c).sum())
        G, B_set = set(B), set(B)
        while G:
            if len(rules) >= max_rules:
                truncated, reason = True, f"Reached rule cap ({max_rules})."
                break
            if time.monotonic() - t0 > timeout_s:
                truncated, reason = True, f"Reached time limit ({timeout_s:.1f}s)."
                break
            T, T_attrs, G_cur, T_cover = [], set(), set(G), set(range(n_rows))
            while G_cur and not T_cover.issubset(B_set):
                best, best_key = None, None
                for j, v, idx_arr in selectors:
                    if j in T_attrs:
                        continue
                    ov = sum(1 for idx in idx_arr if int(idx) in G_cur)
                    if ov == 0:
                        continue
                    key = (ov, -len(idx_arr), -j, -v)
                    if best_key is None or key > best_key:
                        best_key, best = key, (j, v, idx_arr)
                if best is None:
                    break
                bj, bv, b_idx = best
                T.append((bj, bv))
                T_attrs.add(bj)
                bs = set(b_idx.tolist())
                T_cover &= bs
                G_cur &= bs
            if not T:
                break
            if len(T) > 1:
                pruned = list(T)
                for cond in list(T):
                    cand = [x for x in pruned if x != cond]
                    if cand and set(np.flatnonzero(_match_mask(X_int, cand)).tolist()).issubset(B_set):
                        pruned = cand
                T = pruned
            m_idx = np.flatnonzero(_match_mask(X_int, T))
            supp = int((y_int[m_idx] == c).sum())
            rules.append(_format_rule(T, c, attrs, val_names, class_names, supp, len(m_idx), cls_size))
            G -= set(m_idx.tolist())
        if truncated:
            break
    return rules, truncated, reason


def _run_covering(X_int, y_int, attrs, val_names, class_names, lower, max_rules=DEFAULT_MAX_RULES, timeout_s=15.0):
    t0 = time.monotonic()
    rules, truncated, reason = [], False, ""
    n_attrs = X_int.shape[1]
    for c in range(len(class_names)):
        B = sorted(lower[c])
        if not B:
            continue
        cls_size = int((y_int == c).sum())
        uncovered, B_set = set(B), set(B)
        while uncovered:
            if len(rules) >= max_rules:
                truncated, reason = True, f"Reached rule cap ({max_rules})."
                break
            if time.monotonic() - t0 > timeout_s:
                truncated, reason = True, f"Reached time limit ({timeout_s:.1f}s)."
                break
            seed = next(iter(uncovered))
            used, conds, cur_mask = set(), [], np.ones(len(X_int), dtype=bool)
            while True:
                matched = np.flatnonzero(cur_mask)
                if len(matched) > 0 and np.all(y_int[matched] == c):
                    break
                if len(used) >= n_attrs:
                    break
                best_j, best_key, best_nm = -1, None, None
                for j in range(n_attrs):
                    if j in used:
                        continue
                    nm = cur_mask & (X_int[:, j] == int(X_int[seed, j]))
                    m_idx = np.flatnonzero(nm)
                    if len(m_idx) == 0:
                        continue
                    pos = int((y_int[m_idx] == c).sum())
                    key = (pos / len(m_idx), sum(1 for ii in m_idx if int(ii) in uncovered), -len(m_idx), -j)
                    if best_key is None or key > best_key:
                        best_key, best_j, best_nm = key, j, nm
                if best_j < 0:
                    break
                conds.append((best_j, int(X_int[seed, best_j])))
                used.add(best_j)
                cur_mask = best_nm
            if len(conds) > 1:
                pruned = list(conds)
                for cond in list(conds):
                    cand = [x for x in pruned if x != cond]
                    if cand and set(np.flatnonzero(_match_mask(X_int, cand)).tolist()).issubset(B_set):
                        pruned = cand
                conds = pruned
            m_idx = np.flatnonzero(_match_mask(X_int, conds))
            supp = int((y_int[m_idx] == c).sum())
            rules.append(_format_rule(conds, c, attrs, val_names, class_names, supp, len(m_idx), cls_size))
            newly = set(m_idx.tolist()) & uncovered
            if not newly:
                uncovered.discard(seed)
            else:
                uncovered -= newly
        if truncated:
            break
    return rules, truncated, reason


def _run_exhaustive(X_int, y_int, attrs, val_names, class_names, lower, max_len=4, max_rules=DEFAULT_MAX_RULES, timeout_s=DEFAULT_EXHAUSTIVE_TIMEOUT):
    n_rows, n_attrs = X_int.shape
    if n_attrs > MAX_EXHAUSTIVE_ATTRS:
        raise ValueError(
            f"Exhaustive algorithm is limited to {MAX_EXHAUSTIVE_ATTRS} conditional attributes "
            f"(dataset has {n_attrs}). Use Select & Reorder Attributes or LEM2 / Covering / MLEM2 / DTree."
        )
    if n_rows > MAX_EXHAUSTIVE_ROWS:
        raise ValueError(
            f"Exhaustive algorithm is limited to {MAX_EXHAUSTIVE_ROWS} objects "
            f"(dataset has {n_rows}). Use Random Sample or LEM2 / Covering / MLEM2 / DTree."
        )
    t0 = time.monotonic()
    max_len = max(1, min(6, int(max_len), n_attrs))
    truncated, reason = False, ""
    class_sizes = {c: int((y_int == c).sum()) for c in range(len(class_names))}
    found_rules: Dict[Any, Dict[str, Any]] = {}
    accepted_by_cls: Dict[int, List[frozenset]] = {c: [] for c in range(len(class_names))}
    for k in range(1, max_len + 1):
        if truncated:
            break
        for col_comb in itertools.combinations(range(n_attrs), k):
            if time.monotonic() - t0 > timeout_s:
                truncated, reason = True, f"Stopped safely at time limit ({timeout_s:.1f}s) during length k={k}."
                break
            if len(found_rules) >= max_rules:
                truncated, reason = True, f"Stopped safely at rule cap ({max_rules})."
                break
            buckets: Dict[tuple, List[int]] = {}
            for i in range(n_rows):
                buckets.setdefault(tuple(int(X_int[i, j]) for j in col_comb), []).append(i)
            for key_vals, members in buckets.items():
                labels = {int(y_int[i]) for i in members}
                if len(labels) != 1:
                    continue
                c = next(iter(labels))
                cond_list = tuple((col_comb[p], key_vals[p]) for p in range(k))
                rkey = (c, cond_list)
                if rkey in found_rules:
                    continue
                cset = frozenset(cond_list)
                if any(prev.issubset(cset) for prev in accepted_by_cls[c]):
                    continue
                accepted_by_cls[c].append(cset)
                supp = len(members)
                found_rules[rkey] = _format_rule(list(cond_list), c, attrs, val_names, class_names, supp, supp, class_sizes[c])
                if len(found_rules) >= max_rules:
                    truncated, reason = True, f"Stopped safely at rule cap ({max_rules})."
                    break
            if truncated:
                break
    return sorted(found_rules.values(), key=lambda r: (-r["support"], r["length"], r["text"])), truncated, reason


def _run_dtree_rules(df: pd.DataFrame, max_depth: int = 5):
    spec = _fit_numeric_spec(df, scale=False)
    X = _apply_numeric_spec(df, spec)
    y_raw = df.iloc[:, -1].fillna("?").astype(str).values
    y_codes, y_uniques = pd.factorize(y_raw, sort=True)
    class_names = [str(u) for u in y_uniques]
    attrs = spec["attrs"]
    max_depth = max(1, min(10, int(max_depth or 5)))
    dt = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    dt.fit(X, y_codes)
    tree = dt.tree_
    class_sizes = {c: int((y_codes == c).sum()) for c in range(len(class_names))}
    rules = []

    def _walk(node: int, path: List[Dict[str, Any]]):
        if tree.children_left[node] == tree.children_right[node]:
            counts = tree.value[node][0]
            cls_idx = int(np.argmax(counts))
            total = int(np.sum(tree.n_node_samples[node]))
            # Exact count of rows matching path on training set
            mask = np.ones(len(X), dtype=bool)
            for cond in path:
                j = attrs.index(cond["attribute"])
                if cond["op"] == "<=":
                    mask &= (X[:, j] <= cond["value"])
                else:
                    mask &= (X[:, j] > cond["value"])
            matched = int(mask.sum())
            supp = int((y_codes[mask] == cls_idx).sum()) if matched else 0
            lhs = " AND ".join(f"({c['attribute']} {c['op']} {c['value']:.4g})" for c in path) if path else "TRUE"
            rules.append({
                "conditions": [dict(c) for c in path],
                "decision": class_names[cls_idx],
                "text": f"IF {lhs} THEN class = {class_names[cls_idx]}",
                "support": supp,
                "matched": max(1, matched),
                "confidence": round(float(supp / max(1, matched)), 4),
                "coverage": round(float(supp / max(1, class_sizes[cls_idx])), 4),
                "length": len(path),
            })
            return
        feat = attrs[int(tree.feature[node])]
        thr = round(float(tree.threshold[node]), 4)
        _walk(int(tree.children_left[node]), path + [{"attribute": feat, "op": "<=", "value": thr}])
        _walk(int(tree.children_right[node]), path + [{"attribute": feat, "op": ">", "value": thr}])

    _walk(0, [])
    return rules, spec, False, "", int(len(df)), 1.0


def _run_mlem2_rules(df: pd.DataFrame, max_rules: int = DEFAULT_MAX_RULES, timeout_s: float = 15.0):
    """Modified LEM2 generating numeric half-interval blocks (a <= t, a > t) without pre-discretization."""
    t0 = time.monotonic()
    spec = _fit_numeric_spec(df, scale=False)
    X = _apply_numeric_spec(df, spec)
    y_raw = df.iloc[:, -1].fillna("?").astype(str).values
    y_codes, y_uniques = pd.factorize(y_raw, sort=True)
    class_names = [str(u) for u in y_uniques]
    attrs = spec["attrs"]
    n_rows, n_attrs = X.shape

    # Build candidate (attr_idx, op, threshold, mask_indices_set) blocks
    blocks: List[Tuple[int, str, float, frozenset]] = []
    for j in range(n_attrs):
        vals = np.unique(X[:, j])
        if len(vals) <= 1:
            continue
        if len(vals) <= 6:
            cuts = (vals[:-1] + vals[1:]) / 2.0
        else:
            qs = np.linspace(0.125, 0.875, 7)
            cuts = np.unique(np.quantile(X[:, j], qs))
        for thr in cuts:
            t_r = round(float(thr), 4)
            le_idx = frozenset(np.flatnonzero(X[:, j] <= t_r).tolist())
            gt_idx = frozenset(np.flatnonzero(X[:, j] > t_r).tolist())
            if 0 < len(le_idx) < n_rows:
                blocks.append((j, "<=", t_r, le_idx))
            if 0 < len(gt_idx) < n_rows:
                blocks.append((j, ">", t_r, gt_idx))

    rules, truncated, reason = [], False, ""
    all_idx = frozenset(range(n_rows))
    for c in range(len(class_names)):
        B = frozenset(np.flatnonzero(y_codes == c).tolist())
        if not B:
            continue
        cls_size = len(B)
        G = set(B)
        while G:
            if len(rules) >= max_rules:
                truncated, reason = True, f"Reached rule cap ({max_rules})."
                break
            if time.monotonic() - t0 > timeout_s:
                truncated, reason = True, f"Reached time limit ({timeout_s:.1f}s)."
                break
            chosen: List[Tuple[int, str, float]] = []
            G_cur = set(G)
            T_cov = set(all_idx)
            used_keys = set()
            while G_cur and not T_cov.issubset(B):
                best = None
                best_key = None
                for bi, (j, op, thr, bset) in enumerate(blocks):
                    if bi in used_keys:
                        continue
                    ov = len(G_cur & bset)
                    if ov == 0:
                        continue
                    key = (ov, -len(bset), -j)
                    if best_key is None or key > best_key:
                        best_key = key
                        best = (bi, j, op, thr, bset)
                if best is None:
                    break
                bi, j, op, thr, bset = best
                used_keys.add(bi)
                chosen.append((j, op, thr))
                T_cov &= bset
                G_cur &= bset
            if not chosen:
                break
            # Compute final match & prune redundant conditions
            def _mask_for(clist):
                m = np.ones(n_rows, dtype=bool)
                for cj, cop, cthr in clist:
                    m &= (X[:, cj] <= cthr) if cop == "<=" else (X[:, cj] > cthr)
                return m

            if len(chosen) > 1:
                pruned = list(chosen)
                for cond in list(chosen):
                    cand = [x for x in pruned if x != cond]
                    if cand:
                        cm = _mask_for(cand)
                        if cm.any() and np.all(y_codes[cm] == c):
                            pruned = cand
                chosen = pruned

            fm = _mask_for(chosen)
            matched = int(fm.sum())
            if matched == 0:
                break
            supp = int((y_codes[fm] == c).sum())
            cond_objs = [{"attribute": attrs[j], "op": op, "value": thr} for j, op, thr in chosen]
            lhs = " AND ".join(f"({co['attribute']} {co['op']} {co['value']:.4g})" for co in cond_objs)
            rules.append({
                "conditions": cond_objs,
                "decision": class_names[c],
                "text": f"IF {lhs} THEN class = {class_names[c]}",
                "support": supp,
                "matched": matched,
                "confidence": round(float(supp / max(1, matched)), 4),
                "coverage": round(float(supp / max(1, cls_size)), 4),
                "length": len(cond_objs),
            })
            newly = set(np.flatnonzero(fm).tolist()) & G
            if not newly:
                break
            G -= newly
        if truncated:
            break

    return rules, spec, truncated, reason, int(len(df)), 1.0


def _run_granule_rules(df: pd.DataFrame, max_attrs_per_rule: int = 5, eps: float = GRANULE_EPS, max_rules: int = DEFAULT_MAX_RULES):
    """Build c-Granule epsilon-interval rules from homogeneous granules (unique to Granula Web)."""
    spec = _fit_numeric_spec(df, scale=True)
    X = _apply_numeric_spec(df, spec)
    y_raw = df.iloc[:, -1].fillna("?").astype(str).values
    y_codes, y_uniques = pd.factorize(y_raw, sort=True)
    class_names = [str(u) for u in y_uniques]
    attrs = spec["attrs"]
    n_rows, n_attrs = X.shape
    max_attrs_per_rule = max(1, min(int(max_attrs_per_rule or 5), n_attrs))

    # Build simple deterministic homogeneous covering in normalized [0, 1] space
    covered = np.zeros(n_rows, dtype=bool)
    rules = []
    class_sizes = {c: int((y_codes == c).sum()) for c in range(len(class_names))}
    rng = np.random.default_rng(42)
    perm = rng.permutation(n_rows)

    for i in perm:
        if covered[i]:
            continue
        if len(rules) >= max_rules:
            break
        diff = np.abs(X - X[i]) <= eps
        m = diff.sum(axis=1)
        opp = m[y_codes != y_codes[i]]
        kc = int(opp.max()) if len(opp) else 0
        g_idx = np.flatnonzero(m > kc) if kc < n_attrs else np.array([i])
        if len(g_idx) == 0:
            g_idx = np.array([i])
        covered[g_idx] = True
        center = X[g_idx].mean(axis=0)
        # Select top stable attributes (smallest std inside granule)
        if len(g_idx) > 1 and n_attrs > max_attrs_per_rule:
            stds = X[g_idx].std(axis=0)
            chosen_j = np.argsort(stds)[:max_attrs_per_rule].tolist()
        else:
            chosen_j = list(range(min(n_attrs, max_attrs_per_rule)))
        chosen_j.sort()
        cond_objs = []
        mask = np.ones(n_rows, dtype=bool)
        for j in chosen_j:
            lo = round(float(max(0.0, center[j] - eps)), 3)
            hi = round(float(min(1.0, center[j] + eps)), 3)
            cond_objs.append({"attribute": attrs[j], "op": "in", "lo": lo, "hi": hi})
            mask &= (X[:, j] >= lo) & (X[:, j] <= hi)
        matched = int(mask.sum())
        c = int(y_codes[i])
        supp = int((y_codes[mask] == c).sum())
        lhs = " AND ".join(f"({co['attribute']} ∈ [{co['lo']:.2f}, {co['hi']:.2f}])" for co in cond_objs)
        rules.append({
            "conditions": cond_objs,
            "decision": class_names[c],
            "text": f"IF {lhs} THEN class = {class_names[c]}",
            "support": supp,
            "matched": max(1, matched),
            "confidence": round(float(supp / max(1, matched)), 4),
            "coverage": round(float(supp / max(1, class_sizes[c])), 4),
            "length": len(cond_objs),
        })

    return rules, spec, False, "", int(covered.sum()), round(float(covered.mean()), 4)


def induce_decision_rules(
    df: pd.DataFrame,
    method: str = "lem2",
    bins: int = 5,
    max_len: int = 4,
    max_rules: int = DEFAULT_MAX_RULES,
    timeout_s: float = DEFAULT_EXHAUSTIVE_TIMEOUT,
) -> Dict[str, Any]:
    m = (method or "lem2").strip().lower()
    if m not in ALL_RULE_METHODS:
        raise ValueError(f"Unknown rule method: '{method}'. Choose from {', '.join(ALL_RULE_METHODS)}.")
    n_rows, n_attrs = int(df.shape[0]), int(df.shape[1] - 1)
    if n_attrs < 1 or n_rows < 2:
        raise ValueError("Dataset must have at least 2 rows and 1 conditional attribute.")

    if m == "exhaustive":
        if n_attrs > MAX_EXHAUSTIVE_ATTRS:
            raise ValueError(f"Exhaustive algorithm is limited to {MAX_EXHAUSTIVE_ATTRS} conditional attributes (dataset has {n_attrs}).")
        if n_rows > MAX_EXHAUSTIVE_ROWS:
            raise ValueError(f"Exhaustive algorithm is limited to {MAX_EXHAUSTIVE_ROWS} objects (dataset has {n_rows}).")

    t0 = time.perf_counter()
    discretized_cols: List[str] = []
    if m == "dtree":
        rules, spec, truncated, reason, pos_size, gamma = _run_dtree_rules(df, max_depth=max_len or 5)
        dec = spec["dec"]
        class_names = sorted(df.iloc[:, -1].fillna("?").astype(str).unique().tolist())
    elif m == "mlem2":
        rules, spec, truncated, reason, pos_size, gamma = _run_mlem2_rules(df, max_rules=max_rules, timeout_s=max(timeout_s, 15.0))
        dec = spec["dec"]
        class_names = sorted(df.iloc[:, -1].fillna("?").astype(str).unique().tolist())
    elif m == "granule":
        rules, spec, truncated, reason, pos_size, gamma = _run_granule_rules(df, max_attrs_per_rule=max(3, max_len or 5), max_rules=max_rules)
        dec = spec["dec"]
        class_names = sorted(df.iloc[:, -1].fillna("?").astype(str).unique().tolist())
    else:
        spec = _fit_discretizer(df, bins=bins)
        disc_df = _apply_discretizer(df, spec)
        attrs, dec = spec["attrs"], spec["dec"]
        discretized_cols = list(spec["edges_map"].keys())
        X_int, y_int, val_names, class_names = _encode_table(disc_df, attrs, dec)
        lower, pos_size, gamma = _compute_lower_approximations(X_int, y_int, len(class_names))
        if m == "lem2":
            rules, truncated, reason = _run_lem2(X_int, y_int, attrs, val_names, class_names, lower, max_rules=max_rules, timeout_s=max(timeout_s, 15.0))
        elif m == "covering":
            rules, truncated, reason = _run_covering(X_int, y_int, attrs, val_names, class_names, lower, max_rules=max_rules, timeout_s=max(timeout_s, 15.0))
        else:
            rules, truncated, reason = _run_exhaustive(X_int, y_int, attrs, val_names, class_names, lower, max_len=max_len, max_rules=max_rules, timeout_s=timeout_s)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    by_class = {cn: 0 for cn in class_names}
    for r in rules:
        by_class[r["decision"]] = by_class.get(r["decision"], 0) + 1
    rules_sorted = sorted(rules, key=lambda r: (-r["support"], r["length"], r["decision"]))
    return {
        "method": m,
        "decision_attr": dec,
        "rows": n_rows,
        "attributes": n_attrs,
        "bins": bins if m in ("lem2", "covering", "exhaustive") else None,
        "discretized_cols": discretized_cols,
        "positive_region_size": pos_size,
        "gamma": gamma,
        "n_rules": len(rules_sorted),
        "avg_length": round(float(np.mean([r["length"] for r in rules_sorted])), 2) if rules_sorted else 0.0,
        "avg_support": round(float(np.mean([r["support"] for r in rules_sorted])), 2) if rules_sorted else 0.0,
        "rules_by_class": by_class,
        "truncated": truncated,
        "truncated_reason": reason,
        "time_ms": elapsed_ms,
        "max_len": max_len if m in ("exhaustive", "dtree", "granule") else None,
        "limits": {"max_exhaustive_attrs": MAX_EXHAUSTIVE_ATTRS, "max_exhaustive_rows": MAX_EXHAUSTIVE_ROWS, "timeout_s": timeout_s, "max_rules": max_rules},
        "rules": rules_sorted,
        "_spec": spec,
    }


def classify_with_existing_rules(
    rules: List[Dict[str, Any]],
    disc_spec: Dict[str, Any],
    majority_cls: str,
    test_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Classify test_df using pre-generated rules (discrete, numeric, or granule-interval)."""
    mode = disc_spec.get("mode", "discrete")
    attr_names = disc_spec["attrs"]
    attr_idx = {a: i for i, a in enumerate(attr_names)}

    if mode in ("numeric", "scaled"):
        X_te = _apply_numeric_spec(test_df, disc_spec)
        compiled = []
        for r in rules:
            conds = []
            for c in r["conditions"]:
                j = attr_idx.get(c["attribute"])
                if j is None:
                    continue
                op = c.get("op", "=")
                if op == "in":
                    conds.append((j, "in", float(c["lo"]), float(c["hi"])))
                else:
                    conds.append((j, op, float(c["value"]), 0.0))
            compiled.append((conds, str(r["decision"]), float(r["support"] * r["confidence"])))
        preds, unmatched = [], 0
        for i in range(len(X_te)):
            row = X_te[i]
            votes: Dict[str, float] = {}
            for conds, dec, w in compiled:
                ok = True
                for j, op, v1, v2 in conds:
                    xv = row[j]
                    if op == "<=" and not (xv <= v1):
                        ok = False; break
                    elif op == ">" and not (xv > v1):
                        ok = False; break
                    elif op == "in" and not (v1 <= xv <= v2):
                        ok = False; break
                if ok:
                    votes[dec] = votes.get(dec, 0.0) + w
            if votes:
                preds.append(max(votes.items(), key=lambda kv: kv[1])[0])
            else:
                unmatched += 1
                preds.append(majority_cls)
        return {
            "y_pred_labels": preds,
            "unmatched_count": unmatched,
            "unmatched_pct": round(100.0 * unmatched / max(1, len(X_te)), 1),
            "majority_fallback": majority_cls,
        }

    # Discrete mode (LEM2 / Covering / Exhaustive)
    te_disc = _apply_discretizer(test_df, disc_spec)
    compiled_d = [
        (tuple((c["attribute"], c["value"]) for c in r["conditions"]), str(r["decision"]), float(r["support"] * r["confidence"]))
        for r in rules
    ]
    preds, unmatched = [], 0
    te_records = te_disc[attr_names].to_dict(orient="records")
    for row in te_records:
        votes: Dict[str, float] = {}
        for conds, dec, w in compiled_d:
            if all(row.get(a) == v for a, v in conds):
                votes[dec] = votes.get(dec, 0.0) + w
        if votes:
            preds.append(max(votes.items(), key=lambda kv: kv[1])[0])
        else:
            unmatched += 1
            preds.append(majority_cls)
    return {
        "y_pred_labels": preds,
        "unmatched_count": unmatched,
        "unmatched_pct": round(100.0 * unmatched / max(1, len(te_records)), 1),
        "majority_fallback": majority_cls,
    }


def classify_with_rules(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    method: str = "lem2",
    bins: int = 5,
    max_len: int = 4,
    max_rules: int = 1000,
    timeout_s: float = 8.0,
) -> Dict[str, Any]:
    res = induce_decision_rules(train_df, method=method, bins=bins, max_len=max_len, max_rules=max_rules, timeout_s=timeout_s)
    spec = res.pop("_spec")
    majority_cls = str(train_df.iloc[:, -1].fillna("?").astype(str).value_counts().index[0])
    pred_out = classify_with_existing_rules(res["rules"], spec, majority_cls, test_df)
    res.update(pred_out)
    return res
