from paths import DEV, STAGE


import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from baseline import rd, save, R
from plotstyle import title, finish, grid, grey, teal, blue, orange

colors = [teal, orange, blue, "#854c89"]
names = ["Max", "2 slices", "2 mm", "3 mm"]
groups = ["A", "V"]


def hierarchy():
    p = rd("source_magnitude").query('units=="all" and tol==0.5')
    labels = ["Readers", "Spatial settings", "Support rules", "Grid only", "Interpolation only"]
    order = ["readers", "spatial", "rules", "grid", "interpolation"]
    f, axs = plt.subplots(1, 3, figsize=(13.6, 6.1), sharey=True)
    f.subplots_adjust(left=0.139, right=0.966, top=0.77, bottom=0.2, wspace=0.17)
    title(
        f,
        "Sources of contact-grade disagreement",
        "Each comparison varies one factor at a time. Points are patient-weighted means across matched configurations at 0.5 mm tolerance.",
    )
    for j, (ax, group, lab) in enumerate(
        zip(axs, ["all", "A", "V"], ["All vessels", "Arteries", "Veins"])
    ):
        ax.set_title(chr(65 + j) + "    " + lab, loc="left")
        ax.axhspan(2.53, 4.5, color="#f3f7fa", zorder=-5)
        ax.axhline(2.5, color=grid, lw=0.85)
        for k, (tag, m, c, off) in enumerate(
            [("new30", "o", teal, -0.135), ("dev40", "D", blue, 0.135)]
            if DEV
            else [(STAGE, "o", teal, 0)]
        ):
            data = p[(p.cohort == tag) & (p.group == group)].set_index("source").loc[order]
            y = np.arange(5) + off
            v = data["mean"].values * 100
            ax.hlines(y, 0, v, color=c, alpha=0.44, lw=2.7)
            ax.scatter(v, y, marker=m, color=c, s=42)
            for q, z in zip(v, y):
                ax.text(
                    q + 0.62 if np.isfinite(q) else 0.5,
                    z,
                    f"{q:.1f}" if np.isfinite(q) else "NA",
                    va="center",
                    color=c,
                    fontsize=9,
                )
        ax.set(
            ylim=(4.52, -0.54),
            xlim=(0, max(25, p["mean"].max() * 100 + 4)),
            yticks=np.arange(5),
            yticklabels=labels,
            xlabel="Discordant grades (%)",
        )
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
    f.legend(
        handles=[
            Line2D([], [], ls="none", marker=m, color=c, label=l)
            for m, c, l in (
                [("o", teal, "New 30"), ("D", blue, "Combined 40")]
                if DEV
                else [("o", teal, STAGE)]
            )
        ],
        loc="lower center",
        bbox_to_anchor=(0.55, 0.054),
        ncols=2,
    )
    finish(
        f,
        "fig2_variance_hierarchy",
        "Shaded rows isolate two components of spatial settings. Rates are not additive. Matched patients contribute equally.",
    )


def tradeoff():
    p = rd("contact_risk").query("method=='B' and tol==0.5 and units=='all'")
    x = rd("cross_detail_primary").query("method=='B' and tol==0.5")
    f, axs = plt.subplots(2, 3, figsize=(14.2, 8.25))
    f.subplots_adjust(
        left=0.072, right=0.979, top=0.785, bottom=0.124, hspace=0.49, wspace=0.23
    )
    title(
        f,
        "Support rules across simulated slice spacings",
        "Linear interpolation at 0.5 mm tolerance    /    Rows separate vessel types    /    "
        + ("Filled = new, open = combined" if DEV else STAGE),
    )
    counts = []
    for i, grp in enumerate(groups):
        for j, (category, name) in enumerate(
            zip(
                ["cross", "high", "solo"],
                ["Grade disagreement", "Majority-contact loss", "Single-vote filtering"],
            )
        ):
            ax = axs[i, j]
            ax.set_title(
                f"{chr(65 + 3 * i + j)}    " + ["Arteries", "Veins"][i] + "  ·  " + name,
                loc="left",
                fontsize=10.8,
            )
            for tag, shift in [("new30", -0.042), ("dev40", 0.042)] if DEV else [(STAGE, 0)]:
                for k, r in enumerate(R):
                    if j == 0:
                        g = x[x.group == grp]
                        if tag == "new30":
                            g = g[g.new == 1]
                        values = [
                            g.groupby("case")[r + u].mean().mean() * 100
                            for u in ["01", "02", "12"]
                        ]
                        n = g.case.nunique()
                    else:
                        g = (
                            p[
                                (p.group == grp)
                                & (p.rule == r)
                                & (p.cohort == tag)
                                & (p.metric == category)
                            ]
                            .set_index("width")
                            .loc[["1.0", "2.5", "5.0"]]
                        )
                        values = g["mean"].values * 100
                        n = g.patients.iloc[0]
                    xx = np.arange(3) + (k - 1.5) * 0.18 + shift
                    ax.plot(
                        xx,
                        values,
                        ls="none",
                        marker="o" if tag != "dev40" else "s",
                        mfc=colors[k] if tag != "dev40" else "white",
                        ms=6.3,
                        mew=1.35,
                        color=colors[k],
                    )
                    counts.append(
                        dict(
                            cohort=tag,
                            group=grp,
                            metric=category,
                            rule=r,
                            patients=n,
                            first=values[0],
                            second=values[1],
                            third=values[2],
                        )
                    )
            if not any(np.isfinite(line.get_ydata()).any() for line in ax.lines):
                ax.text(
                    0.5, 0.5, "No eligible observations", ha="center", transform=ax.transAxes
                )
            ax.set_xlim(-0.48, 2.48)
            ax.set_xticks(
                range(3),
                ["1 vs 2.5", "1 vs 5", "2.5 vs 5"] if j == 0 else ["1.0", "2.5", "5.0"],
            )
            ax.set_ylabel("Patient mean (%)")
            ax.set_xlabel("Spacing pair (mm)" if j == 0 else "Simulated spacing (mm)")
            ax.set_axisbelow(True)
            ax.grid(axis="y", color=grid)
    for j in range(3):
        top = max(ax.get_ylim()[1] for ax in axs[:, j])
        for ax in axs[:, j]:
            ax.set_ylim(-0.045 * top, top * 1.06)
    f.legend(
        handles=[
            Line2D([], [], ls="none", marker="o", ms=7, color=c, label=l)
            for c, l in zip(colors, names)
        ],
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.898),
        columnspacing=3,
    )
    save(counts, "figures/fig3_plot_values")
    finish(
        f,
        "fig3_aggregation_tradeoff",
        "Loss and filtering are measured among native-positive masks on vessels with ≥3/5 and 1/5 positive votes, respectively. Single-vote contacts have no independent truth label.",
    )


def joint():
    p = rd("native_joint").query("mask<=5 and tol==0.5")
    f, axs = plt.subplots(2, 2, figsize=(12.5, 8.9))
    f.subplots_adjust(
        left=0.084, right=0.973, top=0.795, bottom=0.115, hspace=0.43, wspace=0.19
    )
    title(
        f,
        "Maximum contact angle and longitudinal extent",
        "One point per positive native tumor mask and vessel    /    Color encodes positive reader votes for that vessel    /    Native tolerance 0.5 mm",
    )
    palette = ["#9ea6ad", "#dd8529", "#a84a80", "#157084", "#143861"]
    for i, tag in enumerate(
        ["New 30", "Combined 40"] if DEV else [STAGE + "   all", STAGE + "   known units"]
    ):
        for j, grp in enumerate(groups):
            g = p[p.group == grp]
            if DEV and i == 0:
                g = g[g.new == 1]
            if not DEV and i == 1:
                g = g[g.known == 1]
            z = g[g.Max > 0]
            ax = axs[i, j]
            ax.axhspan(150, 210, color="#f3f2e8")
            ax.axhline(180, c=grey, ls="--", lw=0.9)
            ax.set_title(
                f"{chr(65 + 2 * i + j)}    {tag}   ·   "
                + ["Arteries", "Veins"][j]
                + f"      {len(z)}/{len(g)} positive",
                loc="left",
                fontsize=10.6,
            )
            for k, c in enumerate(palette, 1):
                q = z[z.Max_votes == k]
                ax.scatter(
                    q.length_mm,
                    q.Max,
                    color=c,
                    marker="o" if not j else "s",
                    s=29,
                    edgecolors="white",
                    lw=0.45,
                    alpha=0.84,
                )
            q = z[z.native_loss]
            ax.scatter(
                q.length_mm,
                q.Max,
                s=63,
                marker="o" if not j else "s",
                facecolors="none",
                edgecolors="#bb3e1b",
                lw=1.1,
            )
            ax.set(
                ylim=(-9, 375),
                xlim=(-0.4, max(44, p.length_mm.max() + 2)),
                xlabel="Longest contiguous positive run (mm)",
                ylabel="Maximum angle (°)",
                yticks=[0, 90, 180, 270, 360],
            )
            ax.set_axisbelow(True)
            ax.grid(color=grid, lw=0.65)
    f.legend(
        handles=[
            Line2D([], [], marker="o", color=c, label=f"{k}/5", ls="none", ms=7)
            for k, c in enumerate(palette, 1)
        ]
        + [
            Line2D(
                [],
                [],
                marker="o",
                mfc="none",
                color="#bb3e1b",
                ls="none",
                label="Lost under two-slice rule",
                ms=8,
            )
        ],
        ncols=6,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.899),
    )
    finish(
        f,
        "fig4_joint_reporting_map",
        "Shading marks 150°–210°. The dashed line marks 180°. Length is consecutive positive slices × NIfTI spacing. Points at identical coordinates can overlap.",
    )


if __name__ == "__main__":
    hierarchy()
    tradeoff()
    joint()
