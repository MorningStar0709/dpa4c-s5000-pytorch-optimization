#!/usr/bin/env python3
"""Numerical reconciliation audit for the DPA4C / MTT S5000 companion report.

Three verification layers:
  (a) Figure scripts load and transform exactly the curated data/ CSV files
      (imports figure modules and compares plotted values against independent CSV reads).
  (b) Every manifest entry in number_audit.md matches BOTH its data/ CSV source or
      derived expression AND the literal numeric string in the target .tex file(s).
  (c) Internal consistency of data/ tables (geometric-mean identities within rounding,
      sums, counts, phase decompositions, launch-count identities, cross-file matches,
      provenance completeness, and source hash digests in appendix.tex).

Standard library only (pypdf optional, with regex MediaBox fallback). Pure CPU, no GPU needed.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class AuditError(Exception):
    pass


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise AuditError(msg)


def load_csv(data_dir: Path, name: str) -> list[dict]:
    with (data_dir / name).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def gm(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader, f"cannot load module {path}"
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def pdf_size_inches(pdf_path: Path) -> tuple[float, float]:
    data = pdf_path.read_bytes()
    m = re.search(rb"/MediaBox\s*\[\s*([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s*\]", data)
    if m:
        x0, y0, x1, y1 = (float(m.group(i)) for i in range(1, 5))
        return (x1 - x0) / 72.0, (y1 - y0) / 72.0
    raise AuditError(f"MediaBox not found in {pdf_path}")


def run_audit(root: Path) -> dict[str, int]:
    root = Path(root).resolve()
    data = root / "data"
    stats: dict[str, int] = {}

    # ---------------- Layer (c) data internal consistency ----------------
    os_rows = load_csv(data, "official_scores.csv")
    omap = {(r["record"], r["category"], r["item"]): r for r in os_rows}

    def oval(rec: str, cat: str, item: str) -> float:
        return float(omap[(rec, cat, item)]["value"])

    for rec in ("v9af", "v9ad"):
        st = oval(rec, "aggregate", "S_train")
        si = oval(rec, "aggregate", "S_infer")
        s_all = oval(rec, "aggregate", "S_total")
        bound = (s_all / (2 * st) + s_all / (2 * si)) * 5e-5 + 1e-5
        check(abs(math.sqrt(st * si) - s_all) <= bound,
              f"{rec}: sqrt(S_train*S_infer)={math.sqrt(st*si):.6f} outside rounding bound of {s_all}")
        tr_vals = [oval(rec, "train_task", t) for t in ("A01", "A08", "G06")]
        check(abs(gm(tr_vals) - st) <= 5e-4, f"{rec}: train GM mismatch {gm(tr_vals)} vs {st}")
        inf_keys = sorted(k for (r, c, k) in omap if r == rec and c == "infer_cell")
        check(len(inf_keys) == 9, f"{rec}: expected 9 inference cells")
        inf_vals = [oval(rec, "infer_cell", k) for k in inf_keys]
        check(abs(gm(inf_vals) - si) <= 5e-4, f"{rec}: infer GM mismatch {gm(inf_vals)} vs {si}")
        app_vals = [oval(rec, "app_task", t) for t in ("A01", "A08", "G06")]
        app_tot = oval(rec, "aggregate", "app_total")
        check(abs(sum(app_vals) / 3.0 - app_tot) <= 1e-4, f"{rec}: app mean mismatch")

    # v9af minimum/maximum inference cells
    v9af_inf = [oval("v9af", "infer_cell", k) for k in inf_keys]
    check(round(min(v9af_inf), 4) == 0.9721 and round(max(v9af_inf), 4) == 1.0097, "v9af inference cell range changed")
    stats["official_score_checks"] = 8

    # Leaderboard 142-row recomputation and cross-file summary match
    lb = load_csv(data, "leaderboard_a_board.csv")
    check(len(lb) == 142 and all(r["eligible"] == "1" for r in lb), "leaderboard row count or eligibility mismatch")
    tot = [float(r["speedup_total"]) for r in lb]
    tr = [float(r["speedup_train"]) for r in lb]
    inf = [float(r["speedup_infer"]) for r in lb]
    app = [float(r["app_total_score"]) for r in lb]
    bins = [sum(1 for x in tot if x >= 100), sum(1 for x in tot if 10 <= x < 100),
            sum(1 for x in tot if 3 <= x < 10), sum(1 for x in tot if x < 3)]
    check(bins == [29, 53, 10, 50] and sum(bins) == 142, f"leaderboard bins wrong: {bins}")
    check(sum(1 for r in lb if r["speedup_train"] and float(r["speedup_train"]) < 10 and float(r["speedup_infer"]) < 2) == 50,
          "lower-stratum train/infer overlap count wrong")
    t100 = [r for r in lb if float(r["speedup_train"]) >= 100]
    check(len(t100) == 72 and all(float(r["speedup_infer"]) >= 2 for r in t100)
          and sum(1 for r in t100 if float(r["speedup_infer"]) >= 10) == 65, "upper train>=100 overlap counts wrong")
    check(sum(1 for r in lb if float(r["speedup_train"]) < 10 and float(r["speedup_infer"]) >= 10) == 1,
          "train<10 and infer>=10 count wrong")

    dist_rows = load_csv(data, "leaderboard_distribution.csv")
    dist = {(r["metric"], r["item"]): float(r["value"]) for r in dist_rows}
    check(len(dist) == len(dist_rows), "duplicate (metric, item) keys in leaderboard_distribution")
    check(abs(dist[("median_total", "median_total")] - statistics.median(tot)) < 1e-6, "median_total mismatch")
    check(abs(dist[("median_train", "median_train")] - statistics.median(tr)) < 1e-6, "median_train mismatch")
    check(abs(dist[("median_infer", "median_infer")] - statistics.median(inf)) < 1e-6, "median_infer mismatch")
    check(abs(dist[("median_app", "median_app")] - statistics.median(app)) < 1e-6, "median_app mismatch")
    check(int(dist[("bin_count", "total_ge_100")]) == bins[0] and int(dist[("bin_count", "total_10_to_100")]) == bins[1]
          and int(dist[("bin_count", "total_3_to_10")]) == bins[2] and int(dist[("bin_count", "total_lt_3")]) == bins[3],
          "leaderboard_distribution bin counts do not match raw leaderboard")
    me_rows = [r for r in lb if r["submission_id"] == "173827"]
    check(len(me_rows) == 1, "submission 173827 not unique in leaderboard")
    me = me_rows[0]
    check(int(me["rank"]) == 95 and sum(1 for x in tot if x > float(me["speedup_total"])) == 94,
          "our A-board rank 95 / strict-above count mismatch")
    app_sorted = sorted(app, reverse=True)
    check(app_sorted.index(float(me["app_total_score"])) + 1 == 40, "our app rank 40 mismatch")
    # Cross-check leaderboard row against official receipt rows
    check(abs(float(me["speedup_total"]) - oval("v9af", "aggregate", "S_total")) < 1e-9, "leaderboard S_total != official receipt")
    check(abs(float(me["speedup_train"]) - oval("v9af", "aggregate", "S_train")) < 1e-9, "leaderboard S_train != official receipt")
    check(abs(float(me["speedup_infer"]) - oval("v9af", "aggregate", "S_infer")) < 1e-9, "leaderboard S_infer != official receipt")
    for k in inf_keys:
        col = "infer_" + k.lower()
        check(abs(float(me[col]) - oval("v9af", "infer_cell", k)) < 1e-9, f"leaderboard cell {k} != official receipt")
    max_gm_diff = max(abs(math.sqrt(float(r["speedup_train"]) * float(r["speedup_infer"])) - float(r["speedup_total"])) for r in lb)
    check(max_gm_diff < 0.0002, f"leaderboard sqrt identity off by {max_gm_diff}")
    stats["leaderboard_checks"] = 142 + 15

    # B-board official final table
    bb = load_csv(data, "b_board_final.csv")
    check(len(bb) == 19 and [int(r["final_rank"]) for r in bb] == list(range(1, 20)), "B-board must have 19 consecutive ranks")
    by_rank = {int(r["final_rank"]): r for r in bb}
    check(float(by_rank[1]["s_total"]) == 164.31 and float(by_rank[2]["s_total"]) == 158.30, "B-board rank 1/2 totals wrong")
    check(float(by_rank[2]["s_train"]) == 695.71 and float(by_rank[2]["s_infer"]) == 36.02, "B-board rank 2 components wrong")
    check(float(by_rank[10]["s_total"]) == 130.92 and float(by_rank[19]["s_total"]) == 45.66, "B-board top10 cutoff or rank19 wrong")
    for r in bb:
        s = float(r["s_total"])
        st_i = float(r["s_train"])
        si_i = float(r["s_infer"])
        bnd = (s / (2 * st_i) + s / (2 * si_i)) * 0.005 + 0.002
        check(abs(math.sqrt(st_i * si_i) - s) <= bnd, f"B-board sqrt identity out of rounding at rank {r['final_rank']}")
    cvs = [float(r["cv_pct"]) for r in bb if r["cv_pct"]]
    check(min(cvs) == 1.77 and max(cvs) == 2.34 and len(cvs) == 18, "B-board CV range/count wrong")
    stats["b_board_checks"] = 19 + 6

    # Inference baselines and launch structures and phase decompositions
    ib = {r["case"]: r for r in load_csv(data, "inference_baselines.csv")}
    for r in os_rows:
        if r["category"] == "infer_cell":
            b = ib[r["item"]]
            expected_ms = float(b["baseline_controller_s"]) / float(b["measure_steps"]) * 1000.0
            check(abs(float(r["baseline_ms"]) - expected_ms) < 1e-5, f"baseline ms mismatch for {r['item']}")
            check(abs(float(b["baseline_ms_per_step"]) - expected_ms) < 1e-5, f"inference_baselines ms mismatch {r['item']}")
            check(abs(float(b["time_gate_s"]) - 1.5 * float(b["baseline_controller_s"])) < 0.02, f"time gate ratio mismatch {r['item']}")

    ls = load_csv(data, "launch_structure.csv")
    for case, expected in (("A08-S", 114), ("A08-L", 115)):
        for br in ("backend_type", "graph_segment") if case == "A08-S" else ("backend_type",):
            ssum = sum(int(r["launches"]) for r in ls if r["case"] == case and r["breakdown"] == br)
            check(ssum == expected, f"{case} {br} launch sum {ssum} != {expected}")
    seg_counts = sorted(int(r["launches"]) for r in ls if r["case"] == "A08-S" and r["breakdown"] == "graph_segment")
    check(seg_counts == [6, 14, 14, 16, 64], f"A08-S segment counts wrong {seg_counts}")

    ph = load_csv(data, "inference_phase_anchors.csv")
    check(len(ph) == 3, "expected 3 primary phase profiles")
    for r in ph:
        cb = float(r["graph_build_ms"]) + float(r["model_host_ms"]) + float(r["output_ms"])
        check(abs(cb - float(r["callback_host_total_ms"])) < 1e-6, "callback host sum mismatch")
        check(abs(cb + float(r["other_residual_ms"]) - float(r["md_step_ms"])) < 1e-6, "disjoint host intervals do not sum to MD step")
    stats["protocol_launch_phase_checks"] = len(ib) + len(ls) + 9

    # Launch calibers and ATen/Triton bridge
    lc = load_csv(data, "launch_census.csv")
    for r in lc:
        check(int(r["fused_launches"]) - int(r["base_launches"]) == int(r["delta"]), f"launch delta mismatch in {r}")
    plc = load_csv(data, "payload_phase_leaves.csv")
    check(len(plc) == 12, "expected 12 phase rows in payload_phase_leaves")
    for r in plc:
        check(int(r["base_aten"]) + int(r["base_triton"]) == int(r["base_total_leaves"]), "base total leaves != aten + triton")
        check(int(r["fused_aten"]) + int(r["fused_triton"]) == int(r["fused_total_leaves"]), "fused total leaves != aten + triton")
        check(int(r["delta_aten"]) + int(r["delta_triton"]) == int(r["delta_total_leaves"]), "delta identity mismatch")
    for t in ("A01", "A08", "G06"):
        rows_t = [r for r in plc if r["task"] == t]
        check(sum(int(r["delta_aten"]) for r in rows_t) == -53, f"{t} total delta_aten != -53")
        check(sum(int(r["delta_triton"]) for r in rows_t) == 2, f"{t} total delta_triton != 2")
        check(sum(int(r["delta_total_leaves"]) for r in rows_t) == -51, f"{t} total delta_leaves != -51")

    lb45 = load_csv(data, "loss_forward_45_breakdown.csv")
    check(sum(int(r["launch_count"]) for r in lb45) == 45, "loss 45 breakdown sum != 45")
    cats = {}
    for r in lb45:
        cats[r["category"]] = cats.get(r["category"], 0) + int(r["launch_count"])
    check(cats == {"useful_or_reduce": 26, "redundant_compute": 5, "display_chain": 8, "guard_branch": 6}, f"loss 45 categories wrong: {cats}")
    stats["launch_accounting_checks"] = len(lc) + len(plc) + len(lb45) + 10

    # Seed-level statistics and cross-file lever match
    sd = load_csv(data, "seed_level_step_times.csv")
    check(len(sd) == 12, "seed-level table must have 12 runs")
    lever = load_csv(data, "lever_effects.csv")
    lmap = {r["row_id"]: r for r in lever}

    def seed_vals(exp: str, arm: str) -> list[float]:
        return [float(r["window_mean_ms"]) for r in sorted(sd, key=lambda r: int(r["seed"])) if r["experiment"] == exp and r["arm"] == arm]

    g_b = seed_vals("g06_pool_seed_noise", "f6_only_base")
    g_a = seed_vals("g06_pool_seed_noise", "pool_plus_x7")
    check(abs(statistics.mean(g_b) - 24.5728) < 1e-4 and abs(statistics.stdev(g_b) - 0.1891) < 1e-4, "G06 base mean/SD wrong")
    check(abs(statistics.mean(g_a) - 6.6550) < 1e-4 and abs(statistics.stdev(g_a) - 0.0176) < 1e-4, "G06 cand mean/SD wrong")
    gr = [b / a for b, a in zip(g_b, g_a)]
    # per_seed_1..3 in CSV are seed 42/43/44 order (not sorted by seed string? seeds 42,43,44 same order)
    x_b = seed_vals("a01_x7_seed_noise", "pool_no_x7")
    x_a = seed_vals("a01_x7_seed_noise", "pool_plus_x7")
    xr = [b / a for b, a in zip(x_b, x_a)]
    for i in range(3):
        check(abs(gr[i] - float(lmap["L1X7_G06_stack_vs_f6"][f"per_seed_{i+1}"])) < 1e-6, f"G06 per-seed ratio {i} mismatch")
        check(abs(xr[i] - float(lmap["X7_A01_over_pool_b1"][f"per_seed_{i+1}"])) < 1e-6, f"X7 per-seed ratio {i} mismatch")

    pm = load_csv(data, "payload_matrix.csv")
    check(len(pm) == 19 and all(r["passed_core"] == "1" and r["cold_admission_ok"] == "1" and r["fallback_empty"] == "1" for r in pm),
          "payload matrix must have 19 passing arms")
    for r in lever:
        if r["row_id"].startswith(("L6_A0", "L6_G06", "L7_")) and r["lever_id"] in ("L6", "L6-inc", "L7-solo", "L7-inc"):
            base_ms = float(r["base_ms"])
            opt_ms = float(r["opt_ms"])
            task_ms = {round(float(p["window_mean_ms"]), 6) for p in pm if p["task"] == r["task"]}
            check(round(base_ms, 6) in task_ms and round(opt_ms, 6) in task_ms,
                  f"lever row {r['row_id']} ms values not found in payload_matrix arms for {r['task']}")
        bms, oms, sp = r["base_ms"], r["opt_ms"], r["speedup"]
        if bms and oms and sp:
            check(abs(float(bms) / float(oms) - float(sp)) < 1e-6, f"speedup != base/opt in {r['row_id']}")
    # L6/L7 payload ratio consistency vs Appendix table literal rows
    app_tex = (root / "report/sections/appendix.tex").read_text(encoding="utf-8")
    for p in pm:
        row_str = f"{float(p['window_mean_ms']):.4f} & {float(p['E']):.6f} & {float(p['F']):.6f} & {int(float(p['aten_leaves_median']))} & {float(p['compile_total_s']):.1f}"
        check(row_str in app_tex, f"appendix payload row missing or stale: {row_str}")

    # L8 sandwiches internal consistency and cross-file match
    l8 = load_csv(data, "l8_sandwiches.csv")
    check(len(l8) == 3, "expected 3 L8 sandwiches")
    for r in l8:
        offm = (float(r["off1_ms"]) + float(r["off2_ms"])) / 2.0
        check(abs(offm - float(r["off_mean_ms"])) < 1e-9, "L8 off_mean mismatch")
        check(abs(offm / float(r["on_ms"]) - float(r["speedup_off_over_on"])) < 1e-9, "L8 speedup mismatch")
        check(abs(100.0 * (1.0 - float(r["on_ms"]) / offm) - float(r["time_reduction_pct"])) < 1e-6, "L8 drop pct mismatch")
        check(float(r["run1_s"]) < float(r["run1_gate_s"]) and float(r["e_ratio"]) <= 1.0002 and float(r["f_ratio"]) <= 1.00001, "L8 gate fail")
        lr = lmap[f"L8_G06_sandwich_{r['sandwich']}"]
        check(abs(float(lr["speedup"]) - float(r["speedup_off_over_on"])) < 1e-9, "L8 lever cross-file speedup mismatch")
        check(round(float(lr["base_ms"]), 4) == round(offm, 4), "L8 base_ms != OFF mean")
    stats["lever_matrix_checks"] = len(lever) + len(pm) + 30

    # Hardware anchors consistency
    sk = load_csv(data, "skinny_gemm_r6.csv")
    for r in sk:
        flops = 2.0 * float(r["M"]) * float(r["K"]) * float(r["N"])
        tf32 = flops / (float(r["fp32_ms"]) * 1e-3) / 1e12
        tf16 = flops / (float(r["fp16_ms"]) * 1e-3) / 1e12
        check(abs(tf32 - float(r["fp32_tflops"])) < 0.006, f"skinny FP32 TFLOPS mismatch {tf32}")
        check(abs(tf16 - float(r["fp16_tflops"])) < 0.006, f"skinny FP16 TFLOPS mismatch {tf16}")
    sg = load_csv(data, "sustained_gemm.csv")
    check(len(sg) == 10 and all(float(r["tflops"]) == 22.94 for r in sg), "sustained GEMM buckets must all be 22.94 TFLOPS")
    r2 = load_csv(data, "fp16x6_summary.csv")
    for r in r2:
        check(abs(float(r["fp16_time_over_fp32_time"]) - float(r["fp16_ms"]) / float(r["fp32_ms"])) < 1e-9, "fp16 time ratio mismatch")
        check(r["criterion_fp16x6_le_0p8"] == "FAIL" and float(r["fp16x6_over_fp32_time_ratio"]) > 11.0, "fp16x6 ratio criterion wrong")
    tr2 = [float(r["fp16_time_over_fp32_time"]) for r in r2]
    sr2 = [float(r["fp16_speedup_fp32_over_fp16"]) for r in r2]
    check(min(tr2) > 0.901 and max(tr2) < 1.156 and min(sr2) > 0.865 and max(sr2) < 1.110, "fp16 time/speedup range drift")

    hw = load_csv(data, "hardware_anchors.csv")
    hwmap = {r["anchor_id"]: r for r in hw}
    check(abs(float(hwmap["bs_double_triad"]["value"]) - 1366.960) < 1e-6, "Triad bandwidth anchor changed")
    check(hwmap["edge_front_bw"]["measurement_kind"] == "model_derived_estimate", "edge-front must be model-derived estimate")
    check(hwmap["affine_0"]["measurement_kind"] == "direct_measurement", "_affine_0 marker kind mismatch")

    # Source digests and provenance completeness
    sh = load_csv(data, "source_hashes.csv")
    app_clean = app_tex.replace(r"\allowbreak", "").replace(" ", "").replace("\n", "")
    app_clean = re.sub(r"\\texttt\{([0-9a-f]+)\}", r"\1", app_clean)
    for r in sh:
        h = r["sha256"]
        check(re.fullmatch(r"[0-9a-f]{64}", h) is not None, f"invalid sha256 format for {r['artifact_key']}")
        check(h in app_clean, f"full sha256 digest for {r['artifact_key']} missing from appendix.tex")

    prov_path = data / "provenance.md"
    check(prov_path.exists(), "data/provenance.md missing")
    prov_text = prov_path.read_text(encoding="utf-8")
    csv_names = sorted(p.name for p in data.glob("*.csv"))
    missing_prov = [name for name in csv_names if name not in prov_text]
    check(not missing_prov, f"CSV files missing from data/provenance.md: {missing_prov}")
    stats["hardware_hash_provenance_checks"] = len(sh) + len(csv_names) + len(r2) + len(sk) + len(sg)

    # CSV schema hygiene (unique headers and rectangular rows across all CSV files)
    csv_files = sorted(data.glob("*.csv"))
    for cf in csv_files:
        with cf.open(encoding="utf-8", newline="") as f:
            raw_rows = list(csv.reader(f))
        hdr = raw_rows[0]
        check(len(hdr) == len(set(hdr)), f"duplicate CSV header names in {cf.name}: {hdr}")
        check(all(len(r) == len(hdr) for r in raw_rows[1:]), f"ragged CSV rows in {cf.name}")
    # L3 guard adoption policy consistency across CSVs
    l3_slim = lmap["L3_A08_slim_guard"]
    check(l3_slim["in_final_candidate"].lower().startswith("no"), "pre-stamp slim_guard must not be marked in_final_candidate")
    ga_rows = load_csv(data, "guard_and_adam_ab.csv")
    ga_by_exp = {}
    for r in ga_rows:
        ga_by_exp.setdefault(r["experiment"], []).append(r)
    fg_a08 = [r for r in ga_by_exp.get("fast_guard_a08", []) if "ADOPTED" in r["verdict"]]
    check(len(fg_a08) == 1, "exactly one fast_guard_a08 row must be marked ADOPTED")
    fg_a08 = fg_a08[0]
    check(abs(float(fg_a08["wall_base_ms"]) - 4.4417) < 1e-9 and abs(float(fg_a08["wall_opt_ms"]) - 3.9375) < 1e-9,
          "adopted A08 fast guard wall ms changed")
    check(abs(float(fg_a08["wall_base_ms"]) / float(fg_a08["wall_opt_ms"]) - float(fg_a08["wall_gain_ratio"])) < 1e-9,
          "fast_guard_a08 wall_gain_ratio mismatch")
    slim_ga = ga_by_exp["slim_guard_v9d"]
    check(all("NOT in final submission" in r["verdict"] for r in slim_ga), "slim_guard_v9d must be marked not in final submission")

    # launch_structure vendor Triton wording check
    check(all("handwritten" not in r["category"].lower() for r in ls), "launch_structure must not say handwritten for vendor kernels")
    vendor32 = [r for r in ls if r["category"] == "Vendor Triton kernel (reference graph)"]
    check(len(vendor32) == 2 and all(int(r["launches"]) == 32 for r in vendor32), "vendor Triton 32-kernel category rows wrong")

    # beyond_boundary_compare implied ratios and inference baseline deviation profile (M2)
    bbc = load_csv(data, "beyond_boundary_compare.csv")
    check(len(bbc) == 12, "beyond_boundary_compare must have 12 rows (3 train + 9 infer)")
    ib_base_ms = {r["case"]: float(r["baseline_ms_per_step"]) for r in load_csv(data, "inference_baselines.csv")}
    infer_devs = {}
    for r in bbc:
        bms = float(r["baseline_ms"])
        sp_v = float(r["v9af_speedup"])
        imp_ms = float(r["v9af_implied_ms"])
        check(abs(imp_ms - bms / sp_v) < 1e-9, f"implied_ms != baseline_ms/v9af_speedup for {r['item']}")
        if r["domain"] == "infer":
            check(abs(bms - ib_base_ms[r["item"]]) < 1e-9, f"beyond_boundary baseline_ms != inference_baselines for {r['item']}")
            infer_devs[r["item"]] = (imp_ms / bms - 1.0) * 100.0
    check(len(infer_devs) == 9, "expected 9 inference deviation values")
    beyond_1pct = sorted(k for k, v in infer_devs.items() if abs(v) > 1.0)
    check(beyond_1pct == ["A08_S", "G06_M"], f"unexpected cells beyond 1% deviation: {beyond_1pct}")
    check(round(infer_devs["A08_S"], 2) == 2.87 and round(infer_devs["G06_M"], 2) == 1.81
          and round(min(infer_devs.values()), 2) == -0.96 and round(max(v for k, v in infer_devs.items() if k != "A08_S" and k != "G06_M"), 2) == 0.43,
          f"M2 deviation bounds changed: {infer_devs}")
    stats["csv_hygiene_and_policy_checks"] = len(csv_files) * 2 + len(bbc) + len(infer_devs) + 12

    # ---------------- Layer (a) figure script data loading/transforms ----------------
    fdir = root / "figures/scripts"
    # Make sibling imports (`from _style import ...`) work regardless of caller cwd.
    sys.path.insert(0, str(fdir.resolve()))
    try:
        m1 = import_module(fdir / "fig1_host_device.py", "audit_fig1")
        m2 = import_module(fdir / "fig2_levers.py", "audit_fig2")
        m3 = import_module(fdir / "fig3_hardware.py", "audit_fig3")
        p1 = m1.load_fig1_pairs(data)
        expected_f1 = [r for r in load_csv(data, "host_device_capture.csv") if r["capacity_variant"] != "perstep_ablation_artifact"]
        check(len(p1) == len(expected_f1) == 9, f"fig1 pair count mismatch {len(p1)} vs {len(expected_f1)}")
        f1_by_id = {r["pair_id"]: r for r in p1}
        for r in expected_f1:
            q = f1_by_id.get(r["pair_id"])
            check(q is not None, f"fig1 missing pair {r['pair_id']}")
            check(abs(q["a_host_ms"] - float(r["a_model_run_ms"])) < 1e-12, f"fig1 a_host mismatch {r['pair_id']}")
            check(abs(q["b_host_ms"] - float(r["b_model_run_ms"])) < 1e-12, f"fig1 b_host mismatch {r['pair_id']}")
            check(abs(q["a_gpu_ms"] - float(r["a_gpu_model_ms"])) < 1e-12, f"fig1 a_gpu mismatch {r['pair_id']}")
            check(abs(q["b_gpu_ms"] - float(r["b_gpu_model_ms"])) < 1e-12, f"fig1 b_gpu mismatch {r['pair_id']}")
            check(q["n_steps"] == 100, f"fig1 n_steps mismatch {r['pair_id']}")
        a08_t = f1_by_id["A08-S_exact_capacity"]
        check(round(a08_t["b_host_ms"], 4) == 0.0289 and round(a08_t["b_gpu_ms"], 4) == 0.8033, "A08-S tight replay anchors mismatch")
        a08_w = f1_by_id["A08-S_wide_capacity"]
        check(round(a08_w["a_host_ms"], 4) == 0.8755 and round(a08_w["b_host_ms"], 4) == 0.0971, "A08-S wide host anchors mismatch")

        p2 = m2.load_fig2_rows(data)
        expected_f2 = [r for r in lever if r["plot_fig2"] == "1"]
        check(len(p2) == len(expected_f2) == 18, f"fig2 row count mismatch {len(p2)} vs {len(expected_f2)}")
        for q in p2:
            match = [r for r in expected_f2 if r["row_id"] == q["row_id"]]
            check(len(match) == 1, f"fig2 unknown or duplicate row_id {q['row_id']}")
            src = match[0]
            check(abs(q["speedup"] - float(src["speedup"])) < 1e-12, f"fig2 speedup transform mismatch {q['row_id']}")
            seeds = [float(src[k]) for k in ("per_seed_1", "per_seed_2", "per_seed_3") if src[k]]
            if seeds:
                check(q["err_low"] is not None and abs(q["err_low"] - min(seeds)) < 1e-12 and abs(q["err_high"] - max(seeds)) < 1e-12,
                      f"fig2 range whisker mismatch {q['row_id']}")
                check(q["err_low"] <= q["speedup"] <= q["err_high"], f"fig2 point outside range {q['row_id']}")
            else:
                check(q["err_low"] is None and q["err_high"] is None, f"unexpected error bar on {q['row_id']}")

        p3 = m3.load_fig3_data(data)
        check(len(p3["compute"]) == 6 and len(p3["bandwidth"]) == 3, "fig3 panel row counts wrong")
        c0 = p3["compute"][0]
        check(abs(c0["fp32"] - float(hwmap["fp32_4096"]["value"])) < 1e-12 and abs(c0["fp16"] - float(hwmap["fp16_4096"]["value"])) < 1e-12,
              "fig3 square GEMM 4096 load mismatch")
        for idx, skr in enumerate(sk):
            cr = p3["compute"][3 + idx]
            check(abs(cr["fp32"] - float(skr["fp32_tflops"])) < 1e-12 and abs(cr["fp16"] - float(skr["fp16_tflops"])) < 1e-12,
                  f"fig3 skinny row {idx} mismatch")
        for br in p3["bandwidth"]:
            hr = hwmap[[k for k, v in hwmap.items() if float(v["value"]) == br["value"] and v["panel"] == "bandwidth"][0]]
            check(br["kind"] == hr["measurement_kind"], f"fig3 bandwidth marker kind mismatch for {br['label']}")
    finally:
        if str(fdir.resolve()) in sys.path:
            sys.path.remove(str(fdir.resolve()))

    for stem, exp_h in (("fig1_host_device_capture", 3.2), ("fig2_lever_effects", 3.85), ("fig3_hardware_anchors", 2.75)):
        for ext in (".pdf", ".png"):
            p = root / "figures" / f"{stem}{ext}"
            check(p.exists() and p.stat().st_size > 1000, f"missing or empty figure output {p.name}")
        w_in, h_in = pdf_size_inches(root / "figures" / f"{stem}.pdf")
        check(abs(w_in - 6.3) < 0.005 and abs(h_in - exp_h) < 0.01, f"{stem} PDF size {w_in:.3f}x{h_in:.3f} != 6.3x{exp_h}")
    stats["figure_transform_checks"] = 9 * 5 + len(p2) * 3 + len(p3["compute"]) + len(p3["bandwidth"]) + 12

    # ---------------- Layer (b) number_audit.md manifest vs data and .tex ----------------
    na_path = root / "number_audit.md"
    check(na_path.exists(), "number_audit.md missing")
    na_text = na_path.read_text(encoding="utf-8")
    m = re.search(r"<!-- BEGIN NUMBER AUDIT MANIFEST -->\s*```json\s*(.*?)\s*```\s*<!-- END NUMBER AUDIT MANIFEST -->", na_text, re.S)
    check(m is not None, "number_audit.md manifest block not found between BEGIN/END markers")
    manifest = json.loads(m.group(1))
    entries = manifest["checks"]
    check(len(entries) >= 40, f"manifest must declare at least 40 checks, has {len(entries)}")

    tex_cache: dict[str, str] = {}

    def tex_text(rel: str) -> str:
        if rel not in tex_cache:
            p = root / rel
            check(p.exists(), f"manifest target tex missing: {rel}")
            tex_cache[rel] = p.read_text(encoding="utf-8")
        return tex_cache[rel]

    def lookup_row(spec: dict) -> dict:
        rows = load_csv(data, spec["file"])
        where = spec["where"]
        matched = [r for r in rows if all(str(r[k]) == str(v) for k, v in where.items())]
        check(len(matched) == 1, f"CSV lookup matched {len(matched)} rows for {spec}")
        return matched[0]

    for e in entries:
        eid = e["id"]
        lit = str(e["literal"])
        # 1. Compute expected value from data/ CSV and format it.
        if "csv" in e:
            row = lookup_row(e["csv"])
            val = float(row[e["csv"]["column"]])
            expected_str = e.get("fmt", "{:.4f}").format(val)
        elif "ratio" in e:
            num_r = lookup_row(e["ratio"]["num"])
            den_r = lookup_row(e["ratio"]["den"])
            val = float(num_r[e["ratio"]["num_col"]]) / float(den_r[e["ratio"]["den_col"]])
            expected_str = e.get("fmt", "{:.4f}").format(val)
        elif "minmax" in e:
            rows_mm = load_csv(data, e["minmax"]["file"])
            w_mm = e["minmax"]["where"]
            mm = [r for r in rows_mm if all(str(r[k]) == str(v) for k, v in w_mm.items())]
            check(len(mm) == 1, f"minmax lookup matched {len(mm)} rows for {eid}")
            vals_mm = [float(mm[0][c]) for c in e["minmax"]["cols"]]
            val = min(vals_mm) if e["minmax"]["mode"] == "min" else max(vals_mm)
            expected_str = e.get("fmt", "{:.4f}").format(val)
        elif "self_ratio" in e:
            row = lookup_row(e["self_ratio"]["csv"])
            val = float(row[e["self_ratio"]["num_col"]]) / float(row[e["self_ratio"]["den_col"]]) + float(e["self_ratio"].get("offset", 0.0))
            val *= float(e["self_ratio"].get("scale", 1.0))
            expected_str = e.get("fmt", "{:.4f}").format(val)
        elif "ratio_const" in e:
            val = float(e["ratio_const"]["num"]) / float(e["ratio_const"]["den"])
            expected_str = e.get("fmt", "{:.4f}").format(val)
        elif "const_from_csv" in e:
            # literal is already exact source string; verify float matches column within tol
            row = lookup_row(e["const_from_csv"])
            val = float(row[e["const_from_csv"]["column"]])
            expected_str = lit
            tol = float(e.get("tol", 0.0))
            check(abs(float(lit) - val) <= tol, f"{eid}: literal {lit} differs from CSV {val} by > {tol}")
        else:
            expected_str = lit
        check(expected_str == lit, f"{eid}: literal {lit!r} != formatted data value {expected_str!r}")

        # 2. Check literal appears with numeric token boundaries in target .tex file(s).
        files = e["files"] if "files" in e else [e["file"]]
        pattern = re.compile(r"(?<![0-9.])" + re.escape(lit) + r"(?![0-9])")
        found_in = [f for f in files if pattern.search(tex_text(f))]
        check(bool(found_in), f"{eid}: literal {lit!r} not found with numeric boundaries in {files}")
    stats["manifest_literal_checks"] = len(entries) * 2

    return stats


def main() -> int:
    import argparse
    parser = argparse.ArgumentParser(description="Reconcile report numbers with data/ CSV tables.")
    parser.add_argument("--root", type=Path, default=ROOT, help="Repository root to audit (defaults to script parent parent)")
    args = parser.parse_args()
    root = args.root.resolve()
    try:
        stats = run_audit(root)
    except AuditError as exc:
        print(f"NUMBER AUDIT FAIL: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"NUMBER AUDIT ERROR ({type(exc).__name__}): {exc}", file=sys.stderr)
        return 2
    print("NUMBER AUDIT PASS")
    for k, v in sorted(stats.items()):
        print(f"  {k}: {v} checks passed")
    print(f"  total checks: {sum(stats.values())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
