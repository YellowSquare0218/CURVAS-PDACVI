from pathlib import Path
from itertools import combinations
import json, sys, hashlib
import pandas as pd
import numpy as np

fixture = "--check-val5" in sys.argv
stage = "val5" if fixture else "test64"
ref = Path("../v2_1_validation/dev40/NoAnatGate")
root = Path("../v2_1_validation/val5") if fixture else Path("test64")
modes = ["Primary", "NoAnatGate", "StrictCase"]
mode_names = dict(zip(modes, ["v2.1-Primary", "v2.1-NoAnatGate", "v2-StrictCase"]))
rules = ["Max", "Adj", "L2", "L3"]


def read(base, name):
    return pd.read_csv(
        base / (name + ".csv"), dtype={"case": str}, float_precision="round_trip"
    )


def write(a, name):
    if not fixture:
        a.to_csv(name + ".csv", index=False, encoding="utf-8-sig")


def once(d, **kw):
    for k, v in kw.items():
        d = d[d[k] == v]
    assert len(d) == 1, (kw, len(d))
    return d.iloc[0]


def base(d):
    return d[(d.units == "all") & (d.tol == 0.5)]


def series_tables(p, cohort):
    def tab(name):
        d = read(p, name)
        return base(d[d.cohort == cohort]).copy()

    c = tab("location_cross_spacing").query('method=="B" and track=="primary"')
    b = tab("location_paired_bootstrap").query('method=="B" and track=="primary"')
    risk = tab("location_risk")
    rel = tab("five_reader_reliability").query(
        'group=="all" and (track=="native" or (method=="B" and track=="primary"))'
    )
    mat = tab("directional_transitions").query(
        'track=="primary" and method=="B" and rule=="Adj" and location=="all_valid"'
    )
    cr = tab("critical_summary").query('method=="B" or method=="native"')
    src = tab("source_magnitude")
    return c, b, risk, rel, mat, cr, src


def flow():
    p = root / "NoAnatGate"
    head = read(p, "header_audit")
    e = read(p, "input_gate")
    m = read(p, "input_mask_qc")
    z = read(p, "input_vessel_qc")
    v = read(p, "vessels")
    flags = read(root, "gate")
    met = read(root, "metrics")
    stack = read(p, "stack_qc")
    masks = m[m.short == 1].copy()
    masks["index"] = masks["mask"].str.split("_").str[-1].astype(int)
    allf = []
    for r in stack[stack.empty_masks != "[]"].itertuples():
        for j in json.loads(r.empty_masks):
            if j <= 5:
                allf.append([r.case, j, r.vessel, r.method, r.width, r.phase])
    f = pd.DataFrame(allf, columns=["case", "index", "vessel", "method", "width", "phase"])
    f = f.merge(
        masks[["case", "index", "native_layers"]],
        on=["case", "index"],
        how="left",
        validate="m:1",
    )
    f["is_short"] = f.native_layers.notna()
    write(f, "simulation_mask_failures")
    sf = f[f.is_short].drop_duplicates(["case", "index", "method", "width", "phase"])
    g = flags.merge(met.drop(columns="extra"), on="case", validate="m:1")
    write(g, "gate_all_targets")
    write(g[g.flag], "flagged_vessels")
    cohorts = {}
    summaries = []
    for mode in modes:
        folder = root / mode
        selected = read(folder, "vessels")
        a = selected[selected.status == "ok"][["case", "vessel"]]
        ph = read(folder, "matched_phases")
        q = ph[ph.primary]
        cohorts[mode] = a, q
        assert set(map(tuple, a.values)) == set(
            map(tuple, g[g[mode]][["case", "vessel"]].values)
        )
        for r in read(folder, "sample_flow").itertuples():
            summaries.append(
                dict(
                    mode=mode_names[mode],
                    units=r.units,
                    track=r.track,
                    registered=len(e),
                    case_eligible=r.source_patients,
                    case_excluded_input=len(e) - r.source_patients,
                    native_pairs=r.eligible_pairs,
                    matched_patients=r.included,
                    matched_pairs=r.retained_pairs,
                    candidate_phases=r.eligible_phases,
                    matched_phases=r.retained_phases,
                )
            )
    rows = []
    for r in e.itertuples():
        c = r.case
        hd = head[head.case == c]
        tz = z[z.case == c]
        tv = v[v.case == c]
        gt = g[g.case == c]
        sh = masks[masks.case == c]
        miss = sf[sf.case == c]
        raw = hd[hd.file == "image"].iloc[0]
        row = dict(
            case=c,
            dx=raw.dx,
            dy=raw.dy,
            dz=raw.dz,
            ct_unit=raw.unit,
            missing_unit=int(any(hd.unit == "unknown")),
            missing_files="|".join(hd[hd.unit == "unknown"].file),
            valid_headers=int(hd.valid.sum()),
            extra=gt.extra.iloc[0] if len(gt) else "NA",
            input_eligible21=r.eligible21,
            input_strict=r.eligible,
            original_reason=r.reason,
            gap_pairs=int((tz.n_gap > 0).sum()),
            gap_layers=int(tz.n_gap.sum()),
            gap_list="|".join(t.vessel + ":" + t.gap_z for t in tz.itertuples() if t.n_gap),
            absent_pairs=int((tz.n_present == 0).sum()),
            bad_layer_pairs=int((tv.n_bad > 0).sum()) if len(tv) else None,
            bad_layers=int(tv.n_bad.sum()) if len(tv) else None,
            gap_or_bad_pairs=int(((tv.n_bad > 0) | (tv.n_gap > 0)).sum()) if len(tv) else None,
            no_adjacent_pairs=int((tv.status == "no_adjacent").sum()) if len(tv) else None,
            geometry_exclusions="|".join(
                t.vessel + ":" + t.status for t in tv.itertuples() if t.status != "ok"
            ),
            flags="|".join(gt[gt.flag].vessel),
            flag_count=int(gt.flag.sum()),
            one_layer=int((sh.native_layers == 1).sum()),
            two_layers=int((sh.native_layers == 2).sum()),
            short_masks=len(sh),
            short_mask_ids="|".join(sh["mask"]),
            short_masks_any_failure=miss["index"].nunique(),
            short_failed_configs=len(miss),
            masks_any_failed_config=f[f.case == c]["index"].nunique(),
        )
        for mode, (a, q) in cohorts.items():
            u = a[a.case == c]
            w = q[q.case == c]
            row.update(
                {
                    mode + "_native_pairs": len(u),
                    mode + "_vessels": "|".join(sorted(u.vessel)),
                    mode + "_matched_pairs": w.vessel.nunique(),
                    mode + "_matched_phases": len(w),
                }
            )
        rows.append(row)
    cases = pd.DataFrame(rows)
    assert len(cases) == (5 if fixture else 64) and len(head) == 7 * len(cases)
    write(cases, "cohort_flow_test64")
    write(pd.DataFrame(summaries), "cohort_flow_totals")
    print(
        "QC",
        cases.dz.agg(["min", "median", "max"]).to_dict(),
        "missing units",
        cases.missing_unit.sum(),
        "extra",
        cases.extra.value_counts().to_dict(),
    )
    print(
        "QC totals",
        cases[
            [
                "gap_pairs",
                "gap_layers",
                "absent_pairs",
                "bad_layer_pairs",
                "bad_layers",
                "gap_or_bad_pairs",
                "no_adjacent_pairs",
                "flag_count",
                "short_masks",
                "short_masks_any_failure",
                "short_failed_configs",
            ]
        ]
        .sum()
        .to_dict(),
    )
    print(pd.DataFrame(summaries).query('track=="primary"').to_string(index=False))
    return cases


def ratio(x, n):
    return x / n if n else np.nan


def classify(x, y):
    if not np.isfinite(x) or not np.isfinite(y):
        return "无法判定"
    if abs(x) < 1e-12:
        return "完全复现" if abs(y) < 1e-12 else "未复现"
    if x * y <= 0 or abs(y) < 1e-12:
        return "未复现"
    return "完全复现" if abs(y) + 1e-12 >= abs(x) else "方向一致但效应减弱"


def effects(t):
    c, b, r, rel, mat, cr, src = t
    out = {}

    def put(area, label, unit, value, contrast=False, low=np.nan, high=np.nan):
        out[(area, label, unit, contrast)] = (value, low, high)

    for loc, nm in [("all_valid", "全部"), ("trunk", "主干")]:
        for k in rules:
            y = once(c, group="all", rule=k, location=loc)
            put("跨层距", nm + " " + k + " 不一致率", "%", 100 * y["mean"])
        for k in ["L2", "Max"]:
            d = once(b, group="all", versus_Adj=k, location=loc)
            put("跨层距", nm + " " + k + " − Adj", "百分点", d.delta_pp, True, d.low, d.high)
        risk = r[
            (r.track == "primary")
            & (r.method == "B")
            & (r.group == "all")
            & (r.location == loc)
        ]
        for key, lb in [("high", "高共识丢失"), ("solo", "单人过滤")]:
            z = risk[risk.metric == key].set_index(["rule", "width"])["mean"] * 100
            for w in ["1.0", "2.5", "5.0"]:
                put(lb, nm + " Adj " + w + " mm", "%", z["Adj", w])
            if key == "high":
                for lo, hi in [("1.0", "2.5"), ("2.5", "5.0"), ("1.0", "5.0")]:
                    put(
                        lb,
                        nm + " Adj " + hi + " − " + lo + " mm",
                        "百分点",
                        z["Adj", hi] - z["Adj", lo],
                        True,
                    )
            for k in rules:
                put(lb, nm + " 合并 " + k, "%", z[k, "all"])
            for u, v in [("Adj", "Max"), ("Adj", "L2"), ("L2", "Max")]:
                put(
                    lb, nm + " 合并 " + u + " − " + v, "百分点", z[u, "all"] - z[v, "all"], True
                )
    h = once(r, track="native", group="A", rule="Adj", metric="high", location="all_valid")
    put(
        "原生动脉",
        "原生高共识丢失事件存在",
        "0/1",
        int(h.events > 0) if h.total else np.nan,
        True,
    )
    for name, lb in [("fleiss", "κ"), ("ordinal_alpha", "α"), ("icc21", "ICC(2,1)")]:
        z = rel.set_index(["rule", "width"])
        for k in ["Max", "Adj", "L2", "L3"]:
            for w in [0.0, 1.0, 2.5, 5.0]:
                a = z.loc[(k, w)]
                put(
                    "可靠性",
                    lb + " " + k + (" 原生" if not w else f" {w} mm"),
                    "系数",
                    a[name],
                    False,
                    a[name + "_lo"],
                    a[name + "_hi"],
                )
        put(
            "可靠性",
            lb + " Adj 5 − 1 mm",
            "系数差",
            z.loc[("Adj", 5.0), name] - z.loc[("Adj", 1.0), name],
            True,
        )
        put(
            "可靠性",
            lb + " 5 mm Adj − Max",
            "系数差",
            z.loc[("Adj", 5.0), name] - z.loc[("Max", 5.0), name],
            True,
        )
    for grp, group in [("A", "动脉"), ("V", "静脉")]:
        for refname, title in [("max", "原生Max"), ("same", "原生同规则")]:
            d = once(mat, group=grp, reference=refname, width="all")
            put("方向", group + " 对" + title + " 降级", "%", 100 * d.down_micro)
            put("方向", group + " 对" + title + " 升级", "%", 100 * d.up_micro)
            put(
                "方向",
                group + " 对" + title + " 降级−升级",
                "百分点",
                100 * (d.down_micro - d.up_micro),
                True,
            )
            for k in rules:
                z = cr[
                    (cr.group == grp)
                    & (cr.ref == refname)
                    & (cr.width == "all")
                    & (cr.method == "B")
                    & (cr.rule == k)
                ]
                net = np.nan
                for met, tag in [("up", "上跨"), ("down", "下跨"), ("flip", "总翻转")]:
                    pct = (
                        100 * ratio(z.iloc[0][met], z.iloc[0].comparisons) if len(z) else np.nan
                    )
                    put(
                        "临界区",
                        group + " " + k + " 对" + title + " " + tag,
                        "%",
                        pct,
                        met != "flip",
                    )
                if len(z):
                    net = 100 * ratio(z.iloc[0].down - z.iloc[0].up, z.iloc[0].comparisons)
                put(
                    "临界区",
                    group + " " + k + " 对" + title + " 下跨−上跨",
                    "百分点",
                    net,
                    True,
                )
    s = src[src.group == "all"].set_index("source")["mean"] * 100
    sources = ["readers", "spatial", "rules", "interpolation"]
    for key in sources + ["grid"]:
        put("误差源", key, "%", s[key])
    for i, j in combinations(sources, 2):
        put("误差源", i + " − " + j, "百分点", s[i] - s[j], True)
    return out


def export():
    cases = flow()
    dev = effects(series_tables(ref, "dev40"))
    data = {mode: series_tables(root / mode, stage) for mode in modes}
    modescores = {m: effects(t) for m, t in data.items()}
    rows = []
    for key, (x, lo, hi) in dev.items():
        row = dict(
            section=key[0], measure=key[1], unit=key[2], dev40=x, dev40_low=lo, dev40_high=hi
        )
        for m in modes:
            k = mode_names[m]
            y, l, h = modescores[m][key]
            row.update(
                {
                    k: y,
                    k + "_low": l,
                    k + "_high": h,
                    k + "_assessment": classify(x, y) if key[3] else "描述项",
                }
            )
        rows.append(row)
    card = pd.DataFrame(rows)
    write(card, "dev40_vs_test64_scorecard")
    for i, n in enumerate(
        [
            "cross_spacing",
            "paired_ci",
            "risk_tradeoff",
            "reliability",
            "direction",
            "critical",
            "source",
        ]
    ):
        merged = pd.concat(
            [data[m][i].assign(mode=mode_names[m]) for m in modes], ignore_index=True
        )
        if i == 2:
            merged = merged.query(
                'method=="B" and track=="primary" and metric in ["high","solo"]'
            )
        write(merged, "main_" + n)
    print("scorecard", len(card), "rows")


if __name__ == "__main__":
    export()
