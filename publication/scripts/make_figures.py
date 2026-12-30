#!/usr/bin/env python3
"""Draw every data figure from the CSV files in publication/results."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

from figstyle import FAMILIES, FAMILY, INK, MUTED, NAMES, SEED_MARK, SEEDS, plt, marker, save
from reproduce_statistics import interval, small_sample

ROOT = Path(__file__).resolve().parents[1]
DELTA = "Target minus nearby retention (percentage points)"
BLUE, ORANGE, AQUA = FAMILY["defocus"], FAMILY["motion"], FAMILY["contrast"]


def seed_handles(color=MUTED):
    return [Line2D([], [], marker=SEED_MARK[s], color=color, ls="none", ms=6, label=f"Seed {s}") for s in SEEDS]


def zero(ax, axis="x"):
    (ax.axvline if axis == "x" else ax.axhline)(0, color=MUTED, lw=1.2, ls=(0, (6, 4)), zorder=1)


def workflow(t, out):
    c = t["cohort_cascade"]
    low, high = c.eligible.min(), c.eligible.max()
    first = t["external_ddr_clean"][["arch", "seed"]].drop_duplicates().shape[0]
    more = t["stronger_ddr_clean"][["arch", "seed"]].drop_duplicates().shape[0]
    word = {2: "two", 6: "six"}
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    ax.set(xlim=(-.05, 12.05), ylim=(0, 7.4))
    ax.axis("off")

    def box(x, y, w, h, head, body, color):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.12", fc="#f3f7fd" if color == BLUE else "#fff5ef" if color == ORANGE else "#eefaf6", ec=color, lw=1))
        ax.text(x + w / 2, y + h - .32, head, ha="center", va="center", weight="bold", fontsize=8.4)
        ax.text(x + w / 2, y + (h - .5) / 2, body, ha="center", va="center", fontsize=7.2, color="#333333", linespacing=1.4)

    ax.text(0, 7.2, "A  The test of one haemorrhage", weight="bold", fontsize=9)
    steps = [("Found when clean", "One-to-one match with\nan annotated haemorrhage"), ("Same change, two places", "48-pixel disk on the haemorrhage\nor on nearby retina"), ("Still found?", "Target minus control,\nwhole photographs resampled")]
    for k, (head, body) in enumerate(steps):
        box(4.1 * k, 5.2, 3.6, 1.6, head, body, BLUE)
        if k < 2:
            ax.annotate("", (4.1 * k + 4.08, 6), (4.1 * k + 3.62, 6), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.1))
    ax.text(0, 4.6, "B  Where it was applied", weight="bold", fontsize=9)
    box(0, 2.4, 5.8, 1.8, "First analysis (IDRiD)", f"Three early-stopped U-Nets, 27 test photographs\n{low} to {high} haemorrhages for each seed\nTest photographs had been explored before", BLUE)
    box(6.2, 2.4, 5.8, 1.8, "Fixed-length training (IDRiD)", f"{word[first].capitalize()} detectors, two architectures, same photographs\nRegion scoring, tissue-matched control\nExploratory", BLUE)
    box(0, .2, 5.8, 1.8, "External test (DDR and TJDR)", f"The same {word[first]} detectors and {word[more]} stronger ones\n338 photographs, not opened before\nPlan published first", ORANGE)
    box(6.2, .2, 5.8, 1.8, "Real loss of detail", "Repeat photographs of the same eye (TJDR)\nStrength of blur in 116 failed photographs\nPlan published before any detector was run", AQUA)
    save(fig, out, "figure1_workflow")


def baseline(t, out):
    o = t["test_operating_points"].query("rule == 'overlap'")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=.32))
    x = np.arange(3)
    for ax_rule, name, color, dx in (("overlap", "Any overlap", BLUE, -.17), ("iou25", "IoU at least 0.25", ORANGE, .17)):
        r = t["test_operating_points"].query("rule == @ax_rule and budget == 1").set_index("seed").loc[list(SEEDS)]
        a.bar(x + dx, 100 * r.sensitivity, .3, color=color, label=name)
        for i, (s, h) in enumerate(zip(100 * r.sensitivity, r.hits)):
            a.text(i + dx, s + .25, f"{h}", ha="center", fontsize=8)
    a.set(xticks=x, xticklabels=[f"Seed {s}" for s in SEEDS], ylabel="Test sensitivity (%)", ylim=(0, 13), title="A  Sensitivity, 536 haemorrhages")
    a.grid(axis="x", visible=False)
    a.legend(loc="upper right", fontsize=7.8, ncols=2, columnspacing=1, handlelength=1.2)
    for s, color in zip(SEEDS, (BLUE, ORANGE, AQUA)):
        r = o[o.seed == s].sort_values("budget")
        b.plot(r.budget, r.fppi, color=color, lw=2, marker=SEED_MARK[s], ms=6, mec="white", mew=.8, label=f"Seed {s}")
    b.plot([.5, 8], [.5, 8], color=MUTED, lw=1.3, ls=(0, (6, 4)))
    b.text(8.4, .55, "dashed: achieved = limit", fontsize=7.5, color=MUTED, ha="right", va="center")
    b.set(xscale="log", yscale="log", xticks=[.5, 1, 2, 4, 8], yticks=[.5, 1, 2, 4, 8, 16], xlabel="Development limit (false positives per image)",
          ylabel="Achieved on test images", title="B  False positives per image", ylim=(.4, 20))
    for ax in (b.xaxis, b.yaxis):
        ax.set_major_formatter(lambda v, _: f"{v:g}")
        ax.set_minor_locator(plt.NullLocator())
    b.legend(loc="upper left", fontsize=7.8)
    save(fig, out, "figure3_baseline")


def forest(t, out):
    d = t["primary_effects_adjusted"]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 4), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, (e, title) in zip(axes, (("2", "A  Moderate (L2)"), ("5", "B  Severe (L5)"), ("5m2", "C  Severe minus moderate"))):
        for i, f in enumerate(FAMILIES):
            for j, s in enumerate(SEEDS):
                r = d.query("family == @f and seed == @s and endpoint == @e").iloc[0]
                y = -(i * 4 + j)
                ax.plot([r.family_low, r.family_high], [y, y], color=FAMILY[f], lw=1.1)
                ax.plot([r.ci_low, r.ci_high], [y, y], color=FAMILY[f], lw=3.6, alpha=.55, solid_capstyle="butt")
                marker(ax, r.estimate, y, FAMILY[f], SEED_MARK[s], size=6.5)
        zero(ax)
        ax.set(title=title, xlim=(-105, 24), xticks=[-100, -75, -50, -25, 0])
        ax.grid(axis="y", visible=False)
    axes[0].set(yticks=[-(i * 4 + j) for i in range(3) for j in range(3)], yticklabels=[f"Seed {s}" for _ in FAMILIES for s in SEEDS], ylim=(-11, 1))
    for i, f in enumerate(FAMILIES):
        axes[0].text(-.36, -(i * 4 + 1), NAMES[f], transform=axes[0].get_yaxis_transform(), ha="center", va="center", rotation=90, weight="bold")
    axes[1].set_xlabel(DELTA)
    fig.legend(handles=[Line2D([], [], color=MUTED, lw=3.6, alpha=.55, label="95% interval"), Line2D([], [], color=MUTED, lw=1.1, label="Interval adjusted for 27 comparisons")],
               loc="upper center", ncols=2, bbox_to_anchor=(.5, .02), fontsize=8)
    save(fig, out, "figure4_effects")


def retention(t, out):
    d = t["paired_outcomes"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True, gridspec_kw=dict(wspace=.1))
    for ax, f in zip(axes, FAMILIES):
        for s in SEEDS:
            r = d.query("family == @f and seed == @s").sort_values("level")
            for near in (False, True):
                y = np.r_[100, 100 * (r.both + (r.nearby_only if near else r.target_only)) / r.lesions]
                color = MUTED if near else FAMILY[f]
                ax.plot([0, 1, 2], y, color=color, lw=1.3 if near else 2, zorder=2)
                for k in (1, 2):
                    marker(ax, k, y[k], color, SEED_MARK[s], filled=not near, size=6)
        ax.set(title=NAMES[f], xticks=[0, 1, 2], xticklabels=["Clean", "Moderate", "Severe"], xlim=(-.15, 2.3), ylim=(-4, 106))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Haemorrhages still detected (%)")
    axes[0].text(.42, 88, "nearby control", fontsize=8, color=MUTED)
    axes[0].text(.05, 8, "on the\nhaemorrhage", fontsize=8)
    axes[2].legend(handles=seed_handles(), loc="upper right", bbox_to_anchor=(1.03, .84), fontsize=7.8)
    save(fig, out, "figureS8_retention")


def severity(t, out):
    c = t["clusters_primary"].query("endpoint == '5m2'")
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    labels, y = [], 0
    for f in FAMILIES:
        for s in SEEDS:
            g = c.query("family == @f and seed == @s")
            r = t["primary_effects_adjusted"].query("family == @f and seed == @s and endpoint == '5m2'").iloc[0]
            q = small_sample(g.sum_pp, g.lesions, 27)
            ax.plot([r.family_low, r.family_high], [y, y], color=FAMILY[f], lw=2.2)
            ax.plot([q["t_family_low"], q["t_family_high"]], [y - .27] * 2, color=MUTED, lw=1.2)
            ax.plot([q["loo_min"], q["loo_max"]], [y, y], color=FAMILY[f], lw=7, alpha=.3, solid_capstyle="butt")
            marker(ax, r.estimate, y, FAMILY[f], SEED_MARK[s], size=6.5)
            labels.append((y, f"{NAMES[f]}, seed {s}"))
            y -= 1
        y -= .5
    zero(ax)
    ax.set(yticks=[a for a, _ in labels], yticklabels=[b for _, b in labels], xlabel="Extra loss at the severe level (percentage points, severe minus moderate)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=[Line2D([], [], color=MUTED, lw=7, alpha=.3, label="Range when one image is left out"), Line2D([], [], color=INK, lw=2.2, label="Adjusted bootstrap interval"),
                       Line2D([], [], color=MUTED, lw=1.2, label="Adjusted jackknife t interval")], loc="upper center", bbox_to_anchor=(.42, -.17), ncols=3, fontsize=7.8)
    save(fig, out, "figureS14_severity")


def radius(t, out):
    d = t["clusters_defocus_levels"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, level, title in zip(axes, (2, 5), ("A  Moderate defocus", "B  Severe defocus")):
        for s, color in zip(SEEDS, (BLUE, ORANGE, AQUA)):
            y, lo, hi = [], [], []
            for kind in ("half", "equal", "one_half"):
                g = d.query("seed == @s and control == @kind and level == @level")
                r = interval(g.sum_pp, g.lesions, 20261227, 1)
                y.append(r["estimate"]); lo.append(r["ci_low"]); hi.append(r["ci_high"])
            x = np.arange(3) + {11: -.07, 17: 0, 29: .07}[s]
            ax.vlines(x, lo, hi, color=color, lw=1.4, alpha=.6)
            ax.plot(x, y, color=color, lw=2, marker=SEED_MARK[s], ms=6.5, mec="white", mew=.8, label=f"Seed {s}")
        zero(ax, "y")
        ax.set(title=title, xticks=range(3), xticklabels=["0.5", "1", "1.5"], xlim=(-.35, 2.35), ylim=(-103, 6))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Target minus nearby\n(percentage points)")
    fig.supxlabel("Disk radius, as a multiple of the haemorrhage's equivalent radius", fontsize=8.5, y=-.04)
    axes[0].legend(loc="lower left", fontsize=7.8)
    save(fig, out, "figureS9_radius")


def matching(t, out):
    d = t["cohort_diagnostics"].query("budget == 1 and family == 'defocus' and cohort == 'own' and level == '2'").set_index(["seed", "rule"]).n
    own = t["rule_effects"]
    rules = [("overlap", "Any overlap"), ("centroid", "Centroid inside"), ("coverage25", "Coverage ≥ 0.25"), ("iou10", "IoU ≥ 0.10"), ("iou25", "IoU ≥ 0.25")]
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, s in zip(axes, SEEDS):
        for i, (r, _) in enumerate(rules):
            for level, color, dy in ((2, BLUE, .16), (5, ORANGE, -.16)):
                e = own.query("seed == @s and rule == @r and level == @level").iloc[0]
                if np.isfinite(e.ci_low) and e.images >= 2:
                    ax.plot([e.ci_low, e.ci_high], [-i + dy] * 2, color=color, lw=1.6)
                marker(ax, e.estimate, -i + dy, color, size=6.5, filled=e.images >= 10)
            n = int(d[s, r])
            ax.text(17, -i, f"{n}", ha="center", va="center", fontsize=8, color=MUTED)
        zero(ax)
        ax.text(17, .62, "n", ha="center", fontsize=8, color=MUTED)
        ax.set(title=f"Seed {s}", xlim=(-105, 26), xticks=[-100, -50, 0], ylim=(-4.6, .9))
        ax.grid(axis="y", visible=False)
    axes[0].set(yticks=[-i for i in range(5)], yticklabels=[n for _, n in rules])
    axes[1].set_xlabel(DELTA)
    fig.legend(handles=[Line2D([], [], marker="o", color=BLUE, label="Moderate defocus"), Line2D([], [], marker="o", color=ORANGE, label="Severe defocus"),
                        Line2D([], [], marker="o", color=MUTED, mfc="white", ls="none", label="Fewer than 10 images")], loc="upper center", ncols=3, bbox_to_anchor=(.5, -.05), fontsize=8)
    save(fig, out, "figureS15_matching_rules")


def margin(t, out):
    d = t["margin_split"].query("level == 2")
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.8), sharey=True, gridspec_kw=dict(wspace=.1))
    for ax, f in zip(axes, FAMILIES):
        ends = []
        for s in SEEDS:
            g = d.query("family == @f and seed == @s").set_index("half").retained_pct
            ax.plot([0, 1], [g["low"], g["high"]], color=FAMILY[f], lw=2)
            for k, h in enumerate(("low", "high")):
                marker(ax, k, g[h], FAMILY[f], SEED_MARK[s], size=7)
        ax.set(title=NAMES[f], xticks=[0, 1], xticklabels=["Nearer the\nthreshold", "Further from\nthe threshold"], xlim=(-.3, 1.3), ylim=(-4, 106))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Haemorrhages still detected\nafter moderate degradation (%)")
    axes[2].legend(handles=seed_handles(), loc="lower right", fontsize=7.8)
    save(fig, out, "figureS16_margin")


def supplementary(t, out):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=.3))
    for s, color in zip(SEEDS, (BLUE, ORANGE, AQUA)):
        e = t["training_epochs"].query("seed == @s")
        a.plot(e.epoch, 100 * e.mean_froc, color=color, lw=2, marker=SEED_MARK[s], ms=5, mec="white", label=f"Seed {s}")
        k = e.mean_froc.idxmax()
        a.plot(e.epoch[k], 100 * e.mean_froc[k], "o", ms=13, mfc="none", mec=color, mew=1.3)
        b.plot(e.epoch, e.loss, color=color, lw=2, marker=SEED_MARK[s], ms=5, mec="white")
    a.set(title="A  Selection score", xlabel="Epoch", ylabel="Mean development sensitivity (%)", ylim=(0, 20), xticks=range(1, 11))
    b.set(title="B  Training loss", xlabel="Epoch", ylabel="Loss", xticks=range(1, 11))
    a.legend(fontsize=7.8, loc="upper right")
    save(fig, out, "figureS1_training")

    fig, ax = plt.subplots(figsize=(4.6, 3.3))
    for s, color in zip(SEEDS, (BLUE, ORANGE, AQUA)):
        g = t["test_froc"].query("seed == @s and images_component_over_half == 0 and fppi > 0 and max_foreground <= .05").sort_values("fppi")
        ax.plot(g.fppi, 100 * g.sensitivity, color=color, lw=2, marker=SEED_MARK[s], ms=5, mec="white", label=f"Seed {s}")
    ax.set(xscale="log", xlabel="False positives per test image", ylabel="Test sensitivity (%)", ylim=(0, None))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.legend(fontsize=7.8)
    save(fig, out, "figureS2_froc")

    fig, ax = plt.subplots(figsize=(5.2, 3.2))
    for s, color in zip(SEEDS, (BLUE, ORANGE, AQUA)):
        g = t["control_count"].query("seed == @s and control == 'fixed'")
        x = np.array([1, 2, 3, 4, 6]) + {11: -.06, 17: 0, 29: .06}[s]
        ax.vlines(x, g.ci_low, g.ci_high, color=color, lw=1.3, alpha=.6)
        ax.plot(x, g.estimate, color=color, lw=2, marker=SEED_MARK[s], ms=6, mec="white", label=f"Seed {s}")
    zero(ax, "y")
    ax.set(xlabel="Gaussian blur sigma (canvas pixels)", ylabel="Target minus nearby\n(percentage points)", xticks=[1, 2, 3, 4, 6], ylim=(-103, 6))
    ax.legend(fontsize=7.8, loc="upper right", bbox_to_anchor=(1, .93))
    save(fig, out, "figureS3_defocus_dose")

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=.3))
    for s, color, dx in zip(SEEDS, (BLUE, ORANGE, AQUA), (-.26, 0, .26)):
        g = t["sensitivity_by_size"].query("seed == @s")
        a.bar(np.arange(3) + dx, 100 * g.sensitivity, .24, color=color, label=f"Seed {s}")
        e = t["effects_by_size"].query("seed == @s and family == 'defocus' and level == 5").reset_index(drop=True)
        ok = e.images.fillna(0) >= 2
        b.vlines((np.arange(3) + dx)[ok], e.ci_low[ok], e.ci_high[ok], color=color, lw=1.4)
        for i in np.flatnonzero(e.n > 0):
            marker(b, i + dx, e.estimate[i], color, SEED_MARK[s], size=6.5, filled=e.images[i] >= 10)
            b.text(i + dx + .04, e.estimate[i] + 3.5, f"{int(e.n[i])}", fontsize=6.8, color=MUTED, va="center")
    names = ["Small\n(up to 235 px²)", "Medium", "Large\n(over 703 px²)"]
    a.set(title="A  Clean test sensitivity", xticks=range(3), xticklabels=names, ylabel="Sensitivity (%)")
    b.set(title="B  Severe defocus effect", xticks=range(3), xticklabels=names, ylabel="Target minus nearby\n(percentage points)", ylim=(-106, 6))
    zero(b, "y")
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
    a.legend(fontsize=7.8, loc="upper left")
    save(fig, out, "figureS4_size")

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    y, ticks = 0, []
    for f in FAMILIES:
        for level in (2, 5):
            for s in SEEDS:
                r = t["peak_probability"].query("seed == @s and family == @f and level == @level").iloc[0]
                yy = y - .22 * SEEDS.index(s)
                ax.plot([r.ci_low, r.ci_high], [yy, yy], color=FAMILY[f], lw=1.5)
                marker(ax, r.estimate, yy, FAMILY[f], SEED_MARK[s], size=5.5)
            ticks.append((y - .22, f"{NAMES[f]}, {'moderate' if level == 2 else 'severe'}"))
            y -= 1
    zero(ax)
    ax.set(yticks=[a for a, _ in ticks], yticklabels=[b for _, b in ticks], xlabel="Change in highest predicted probability inside the haemorrhage (target minus nearby)")
    ax.grid(axis="y", visible=False)
    ax.legend(handles=seed_handles(), fontsize=7.8, loc="center left", bbox_to_anchor=(0, .55))
    save(fig, out, "figureS5_peak_probability")

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True, gridspec_kw=dict(wspace=.08))
    new = t["primary_effects_adjusted"]
    old = t["superseded_first_run"]
    for ax, f in zip(axes, FAMILIES):
        for level, dx in ((2, 0), (5, 1)):
            for s in SEEDS:
                for frame, k, color in ((old.query("level == @level"), -.17, MUTED), (new[new.endpoint == str(level)], .17, FAMILY[f])):
                    r = frame.query("seed == @s and family == @f").iloc[0]
                    x = dx + k + .08 * (SEEDS.index(s) - 1)
                    ax.plot([x, x], [r.ci_low, r.ci_high], color=color, lw=1.3)
                    marker(ax, x, r.estimate, color, SEED_MARK[s], size=5.5)
        zero(ax, "y")
        ax.set(title=NAMES[f], xticks=[0, 1], xticklabels=["Moderate", "Severe"], ylim=(-104, 8), xlim=(-.45, 1.45))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Target minus nearby\n(percentage points)")
    fig.text(.5, -.03, "Grey: superseded first run. Colour: reported run.", ha="center", fontsize=8, color=MUTED)
    save(fig, out, "figureS6_superseded_run")

    h = t["historical_resnet18"]
    fig, ax = plt.subplots(figsize=(4.2, 3))
    x = np.arange(2)
    for k, (col, color, name) in enumerate((("target_retained", BLUE, "On the haemorrhage"), ("nearby_retained", "#b5b5b5", "Nearby control"))):
        v = 100 * h[col] / h.n
        ax.bar(x + (k - .5) * .34, v, .31, color=color, label=name)
        for i in x:
            ax.text(i + (k - .5) * .34, v[i] + 1.5, f"{h[col][i]}/{h.n[i]}", ha="center", fontsize=7.8)
    ax.set(xticks=x, xticklabels=["Moderate defocus", "Severe defocus"], ylabel="Haemorrhages still detected (%)", ylim=(0, 125), yticks=range(0, 101, 25))
    ax.grid(axis="x", visible=False)
    ax.legend(fontsize=7.8, ncols=2, loc="upper center")
    save(fig, out, "figureS7_historical_detector")


def operating_points(t, out):
    d = t["operating_point_effects"].drop_duplicates(["seed", "tau", "level"], keep="first")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, level, title in zip(axes, (2, 5), ("A  Moderate defocus", "B  Severe defocus")):
        for s, color in zip(SEEDS, (BLUE, ORANGE, AQUA)):
            g = d[(d.seed == s) & (d.level == level)].sort_values("n")
            ax.vlines(g.n, g.ci_low, g.ci_high, color=color, lw=1.4, alpha=.6)
            ax.plot(g.n, g.estimate, color=color, lw=1.6, marker=SEED_MARK[s], ms=6.5, mec="white", mew=.8, label=f"Seed {s}")
        zero(ax, "y")
        ax.set(title=title, xlim=(0, 230), ylim=(-103, 6))
    axes[0].set_ylabel("Target minus nearby\n(percentage points)")
    fig.supxlabel("Eligible haemorrhages (more at looser false-positive limits)", fontsize=8.5, y=-.04)
    axes[1].legend(loc="upper right", bbox_to_anchor=(1, .96), fontsize=7.8)
    save(fig, out, "figureS10_operating_points")


def adequacy(t, out):
    d = t["adequacy_effects"].query("rule == 'overlap' and limit == 2")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, level, title in zip(axes, (2, 5), ("A  Moderate", "B  Severe")):
        for i, f in enumerate(FAMILIES):
            old = t["primary_effects_adjusted"].query("seed == 11 and family == @f")
            new = d[d.family == f]
            r, q = (x[x.endpoint.astype(str) == str(level)].iloc[0] for x in (old, new))
            for e, dy, color in ((r, .15, MUTED), (q, -.15, FAMILY[f])):
                ax.plot([e.ci_low, e.ci_high], [-i + dy] * 2, color=color, lw=1.8)
                marker(ax, e.estimate, -i + dy, color, size=7)
        zero(ax)
        ax.set(title=title, xlim=(-105, 8))
        ax.grid(axis="y", visible=False)
    axes[0].set(yticks=[0, -1, -2], yticklabels=[NAMES[f] for f in FAMILIES], ylim=(-2.6, .6))
    fig.supxlabel(DELTA, fontsize=8.5, y=-.05)
    fig.legend(handles=[Line2D([], [], marker="o", color=MUTED, label="Reported seed 11 detector (epoch 1, threshold 0.80)"), Line2D([], [], marker="o", color=INK, mfc=INK, label="Coloured: same seed, 16 epochs, threshold 0.999")],
               loc="upper center", ncols=2, bbox_to_anchor=(.5, -.09), fontsize=8)
    save(fig, out, "figureS11_longer_training")


ARCH = {"unet34": "U-Net", "fpn50": "FPN"}


def scoring(t, out):
    """Pixel threshold against region score, on the same probability maps."""
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=.28))
    colors, names = {"sensitivity_pixel_threshold": ORANGE, "sensitivity_region_score": BLUE}, {"sensitivity_pixel_threshold": "Raise the pixel threshold", "sensitivity_region_score": "Rank regions by score"}
    d = t["baseline_diagnosis"].query("partition == 'test'")
    for m, color in colors.items():
        for (arch, _), g in d[d.measure == m].groupby(["arch", "seed"]):
            axes[0].plot(g.rate, 100 * g.value, color=color, lw=1.6, ls="-" if arch == "unet34" else (0, (4, 2)), marker="o", ms=4)
    axes[0].set(xscale="log", xlabel="False positives per test image", ylabel="Haemorrhages detected (%)", title="A  Same maps, two scorings", ylim=(0, None))
    axes[0].set_xticks([.5, 1, 2, 4, 8], ["0.5", "1", "2", "4", "8"])
    axes[0].minorticks_off()
    e = t["scoring_by_epoch"]
    e = e[e.rate.isin([1, 2, 4, 8])]
    for m, color in colors.items():
        g = e[e.measure == m].groupby("epoch").value.mean()
        axes[1].plot(g.index, 100 * g.to_numpy(), color=color, lw=1.8, marker="o", ms=5)
    axes[1].set(xlabel="Epoch (U-Net, seed 17)", ylabel="Mean selection sensitivity (%)", title="B  Effect on checkpoint choice", ylim=(0, None))
    axes[1].set_xticks(sorted(e.epoch.unique()))
    fig.legend(handles=[Line2D([], [], color=c, lw=1.8, marker="o", ms=5, label=names[m]) for m, c in colors.items()]
               + [Line2D([], [], color=MUTED, lw=1.6, label="U-Net"), Line2D([], [], color=MUTED, lw=1.6, ls=(0, (4, 2)), label="FPN")],
               loc="upper center", ncols=4, bbox_to_anchor=(.5, -.02), fontsize=8)
    save(fig, out, "figure5_scoring")


def converged(t, out, limit=1, name="figure6_converged"):
    d = t["converged_effects"].query("control == 'matched' and limit == @limit")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.2), sharey=True, gridspec_kw=dict(wspace=.08))
    runs = sorted({(a, s) for a, s in zip(d.arch, d.seed)}, key=lambda r: (r[0] != "unet34", r[1]))
    rows = [(f, l) for f in FAMILIES for l in (2, 5)]
    for ax, rule, title in zip(axes, ("overlap", "iou25"), ("A  Any overlap", "B  IoU of at least 0.25")):
        for i, (f, l) in enumerate(rows):
            for j, (arch, seed) in enumerate(runs):
                e = d[(d.rule == rule) & (d.family == f) & (d.level == l) & (d.arch == arch) & (d.seed == seed)].iloc[0]
                y = -i + .3 - .6 * j / max(len(runs) - 1, 1)
                ax.plot([e.ci_low, e.ci_high], [y, y], color=FAMILY[f], lw=1.4)
                marker(ax, e.estimate, y, FAMILY[f], SEED_MARK[seed], arch == "unet34", 5)
        zero(ax)
        ax.set(title=title, xlim=(-105, 8))
        ax.grid(axis="y", visible=False)
    axes[0].set(yticks=[-i for i in range(6)], yticklabels=[f"{NAMES[f]}, {'moderate' if l == 2 else 'severe'}" for f, l in rows], ylim=(-5.6, .6))
    fig.supxlabel("Target minus tissue-matched control (percentage points)", fontsize=8.5, y=.02)
    fig.legend(handles=[Line2D([], [], marker=SEED_MARK[s], color=MUTED, mfc=MUTED if a == "unet34" else "white", ls="none", ms=6, label=f"{ARCH[a]}, seed {s}") for a, s in runs],
               loc="upper center", ncols=6, bbox_to_anchor=(.5, .0), fontsize=8)
    save(fig, out, name)


def precision_recall(t, out):
    d, ap = t["converged_precision_recall"], t["converged_average_precision"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw=dict(wspace=.08))
    for ax, rule, title in zip(axes, ("overlap", "iou25"), ("A  Any overlap", "B  IoU of at least 0.25")):
        for (arch, seed), g in d[d.rule == rule].groupby(["arch", "seed"]):
            v = ap[(ap.arch == arch) & (ap.seed == seed) & (ap.rule == rule)].average_precision.item()
            ax.plot(100 * g.recall, 100 * g.precision, color=BLUE if arch == "unet34" else ORANGE, ls={11: "-", 17: (0, (5, 2)), 29: (0, (1, 1.5))}[seed], lw=1.6, label=f"{ARCH[arch]}, seed {seed}: {v:.2f}")
        ax.set(title=title, xlabel="Haemorrhages detected (%)", xlim=(0, 80), ylim=(0, 102))
        ax.legend(fontsize=7.2, loc="lower left", title="Average precision", title_fontsize=7.2)
    axes[0].set_ylabel("Precision of regions (%)")
    save(fig, out, "figureS12_precision_recall")


def external(t, out):
    """Main endpoints of the external test. Panel B appears once the detectors of part B have been tested."""
    parts = [(title, [t[f"{k}_{s}_effects"] for s in ("ddr", "tjdr")]) for title, k in (("Six detectors, unchanged", "external"), ("Six stronger detectors", "stronger")) if f"{k}_ddr_effects" in t]
    fig, axes = plt.subplots(1, len(parts), figsize=(7.2, 3.4), sharey=True, squeeze=False, gridspec_kw=dict(wspace=.08))
    rows = [(f, l) for f in FAMILIES for l in (2, 5)]
    for ax, letter, (title, sets) in zip(axes[0], "AB", parts):
        for j, d in enumerate(sets):
            for i, (f, l) in enumerate(rows):
                e = d[d.main & (d.family == f) & (d.level == l)].iloc[0]
                y = -i + .16 - .32 * j
                ax.plot([e.adjusted_low, e.adjusted_high], [y, y], color=FAMILY[f], lw=1)
                ax.plot([e.ci_low, e.ci_high], [y, y], color=FAMILY[f], lw=2.8, solid_capstyle="butt")
                marker(ax, e.estimate, y, FAMILY[f], "os"[j], j == 0, 4.5)
        zero(ax)
        ax.set(title=f"{letter}  {title}", xlim=(-105, 8))
        ax.title.set_fontsize(8.5)
        ax.grid(axis="y", visible=False)
    axes[0][0].set(yticks=[-i for i in range(6)], yticklabels=[f"{NAMES[f]}, {'moderate' if l == 2 else 'severe'}" for f, l in rows], ylim=(-5.6, .6))
    fig.supxlabel("Target minus tissue-matched control (percentage points), mean of the detectors", fontsize=8.5, y=.0)
    fig.legend(handles=[Line2D([], [], marker="os"[j], color=MUTED, mfc=(MUTED, "white")[j], ls="none", ms=6, label=n) for j, n in enumerate(("DDR test set, 225 photographs", "TJDR test set, 113 photographs"))],
               loc="upper center", ncols=2, bbox_to_anchor=(.5, -.03), fontsize=8)
    save(fig, out, "figure7_external")


def real_detail(t, out):
    """Strength of real blur, repeat photographs, and all marked haemorrhages."""
    h, r, m = t["real_blur_scale_histogram"], t["real_detail_repeats"], t["real_detail_model"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), gridspec_kw=dict(wspace=.42, width_ratios=(1.15, 1.1, 1)))
    ax, g = axes[0], h[h.measure == "sigma"]
    ax.bar(range(len(g)), 100 * g.share, color="#9db7d5", width=.8)
    ticks = [i for i, v in enumerate(g.value) if v in (0, 1, 2, 3, 4, 6, 10, 16)]
    ax.set(title="A  Real added blur", xlabel="Standard deviation (pixels)", ylabel="Places in failed photographs (%)", xticks=ticks, xticklabels=[f"{g.value.iloc[i]:g}" for i in ticks])
    top = 100 * g.share.max()
    ax.set_ylim(0, top * 1.3)
    for level, name in ((2, "moderate"), (6, "severe")):
        i = list(g.value).index(level)
        ax.plot([i, i], [0, top * 1.12], color=INK, lw=1, ls=(0, (3, 2)))
        ax.text(i, top * 1.15, name, ha="center", fontsize=7.5)
    ax, names = axes[1], ("smallest third of gaps", "middle third of gaps", "largest third of gaps", "gap of at least 0.1")
    for j, group in enumerate(("stronger", "first")):
        for i, n in enumerate(names):
            e = r[(r.group == group) & (r.rule == "iou25") & (r.detectors == "mean") & (r.subset == n)].iloc[0]
            y = -i + .15 - .3 * j
            ax.plot([e.ci_low, e.ci_high], [y, y], color=(BLUE, ORANGE)[j], lw=1.6)
            marker(ax, e.estimate, y, (BLUE, ORANGE)[j], "os"[j], True, 5)
    zero(ax)
    ax.set(title="B  Same haemorrhage twice", xlabel="Sharper minus other photograph\n(percentage points found)", yticks=[0, -1, -2, -3], yticklabels=["Smallest gap", "Middle", "Largest gap", "Main"], ylim=(-3.5, .5))
    ax.legend(handles=[Line2D([], [], marker="os"[j], color=(BLUE, ORANGE)[j], ls="none", ms=5, label=n) for j, n in enumerate(("Stronger", "First six"))], loc="upper center", bbox_to_anchor=(.5, -.32), ncols=2, fontsize=7.5)
    ax.grid(axis="y", visible=False)
    ax = axes[2]
    for i, n in enumerate(("detail on the haemorrhage", "detail nearby")):
        e = m[(m.analysis == "all marked haemorrhages") & (m.rule == "iou25") & (m.term == n)].iloc[0]
        ax.plot([i, i], [e.ci_low, e.ci_high], color=BLUE, lw=1.6)
        marker(ax, i, e.estimate, BLUE, "o", i == 0, 6)
    zero(ax, "y")
    ax.set(title="C  All haemorrhages", ylabel="Points per doubling of detail", xticks=[0, 1], xticklabels=["On it", "Nearby"], xlabel="Place where detail is measured", xlim=(-.6, 1.6))
    ax.grid(axis="x", visible=False)
    save(fig, out, "figure8_real_detail")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "figures")
    a = p.parse_args()
    t = {f.stem: pd.read_csv(f) for f in a.results.glob("*.csv")}
    for draw in (workflow, baseline, forest, retention, severity, radius, matching, margin, supplementary):
        draw(t, a.out)
    operating_points(t, a.out)
    if "adequacy_effects" in t:
        adequacy(t, a.out)
    if "converged_effects" in t:
        scoring(t, a.out)
        converged(t, a.out)
        converged(t, a.out, 4, "figureS13_converged_limit4")
        precision_recall(t, a.out)
    if "external_ddr_effects" in t:
        external(t, a.out)
    if "real_detail_repeats" in t:
        real_detail(t, a.out)


if __name__ == "__main__":
    main()
