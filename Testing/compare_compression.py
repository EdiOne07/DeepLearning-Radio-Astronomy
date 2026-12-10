#!/usr/bin/env python3
"""Compare runs with different compression ratios from their SLURM logs.

Reads each log's "LATENT_DIM=..." line and its "Fold .. | Epoch .. | ... Val NMSE: x
| Val NMSE per pol [P0 P1 P2 P3]: a b c d" lines. If several logs share a
LATENT_DIM, the one with the most epochs is used (on a tie the newest job).

Continued runs (RESUME=...): pass them with --continued. Each one is joined onto
the base log with the same LATENT_DIM, so its epochs 1..N become epochs
151..150+N. Ratios without a continuation are still shown, with their base run.

Outputs (in --out-dir):
  curves.png              validation NMSE vs epoch, one line per compression ratio
  rate_distortion.png     best validation NMSE vs compression ratio, AE vs PCA
  summary.csv             the numbers behind both plots

Examples:
    python Testing/compare_compression.py results/Final_Results/Logs/*.log \
        --out-dir results/Final_Results/Figures

    python Testing/compare_compression.py results/Final_Results/Logs/*.log \
        --continued results/Final_Results/Logs_cosine/*.log \
        --out-dir results/Final_Results/Figures_300
"""

import argparse
import csv
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LATENT_RE = re.compile(r"LATENT_DIM=(\d+)")
EPOCH_RE = re.compile(
    r"Fold \d+/\d+ \| Epoch (\d+)/\d+ .*?Val NMSE: ([0-9.]+)"
    r"(?: \| Val NMSE per pol \[P0 P1 P2 P3\]: ([0-9.]+) ([0-9.]+) ([0-9.]+) ([0-9.]+))?"
)

# PCA fitted on s42, tested on s40 (pca_compressibility.py), keyed by compression ratio.
PCA_CROSS = {4: 0.0308, 8: 0.3650, 16: 0.5723, 32: 0.6990}
INPUT_VALUES = 8 * 64          # per baseline
LATENT_POSITIONS = 16          # 64 channels after two 2x downsamplings


def parse_log(path):
    text = Path(path).read_text(errors="ignore")
    m = LATENT_RE.search(text)
    if not m:
        return None
    epochs = {}
    for line in text.splitlines():
        e = EPOCH_RE.search(line)
        if e:
            # keyed by epoch number, so duplicated lines (copy/paste, resumes) count once
            epochs[int(e.group(1))] = (float(e.group(2)),
                                       float(e.group(3)) if e.group(3) else None)
    if not epochs:
        return None
    order = sorted(epochs)
    return {"path": str(path), "latent": int(m.group(1)),
            "resumed": "Resumed from:" in text,
            "nmse": [epochs[k][0] for k in order], "xx": [epochs[k][1] for k in order]}


def pick_longest(paths, label=""):
    """One log per LATENT_DIM: most epochs wins, on a tie the newest job (sorted by job ID)."""
    runs = {}
    for path in sorted(paths):
        r = parse_log(path)
        if r is None:
            print(f"skipped (no LATENT_DIM or no epochs): {path}")
            continue
        prev = runs.get(r["latent"])
        if prev is None or len(r["nmse"]) >= len(prev["nmse"]):
            if prev is not None:
                print(f"{label}LATENT_DIM={r['latent']}: using {r['path']} ({len(r['nmse'])} epochs) "
                      f"instead of {prev['path']} ({len(prev['nmse'])} epochs)")
            runs[r["latent"]] = r
        else:
            print(f"{label}LATENT_DIM={r['latent']}: ignoring {path} ({len(r['nmse'])} epochs, fewer than "
                  f"{prev['path']})")
    return runs


def ratio_of(latent):
    return INPUT_VALUES / (latent * LATENT_POSITIONS)


def best_of(values):
    i = min(range(len(values)), key=lambda k: values[k])
    return i, values[i]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("logs", nargs="+", help="Base runs")
    parser.add_argument("--continued", nargs="*", default=[],
                        help="Continued (resumed) runs, joined onto the base run with the same LATENT_DIM")
    parser.add_argument("--out-dir", default="compression_figures")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    runs = pick_longest(args.logs)
    if not runs:
        raise SystemExit("No usable logs found.")

    # Join continuations onto their base run.
    split = {}                                      # latent -> number of base epochs
    for latent, c in pick_longest(args.continued, label="continued ").items():
        base = runs.get(latent)
        if base is None:
            print(f"continued LATENT_DIM={latent}: no base run with this LATENT_DIM, skipped ({c['path']})")
            continue
        if not c["resumed"]:
            print(f"WARNING: {c['path']} has no 'Resumed from:' line; joining it anyway")
        split[latent] = len(base["nmse"])
        runs[latent] = {**base,
                        "path": f"{base['path']} + {c['path']}",
                        "nmse": base["nmse"] + c["nmse"],
                        "xx": base["xx"] + c["xx"]}
        print(f"{ratio_of(latent):g}x: joined {len(base['nmse'])} + {len(c['nmse'])} epochs")

    rows = []
    for latent in sorted(runs, reverse=True):          # 4x, 8x, 16x, 32x
        r = runs[latent]
        ratio = ratio_of(latent)
        best_i, best_v = best_of(r["nmse"])
        n_base = split.get(latent, len(r["nmse"]))
        _, best_base = best_of(r["nmse"][:n_base])
        rows.append({
            "latent_dim": latent,
            "compression": f"{ratio:g}x",
            "epochs": len(r["nmse"]),
            "continued_from_epoch": n_base if latent in split else "",
            "best_before_continuation": best_base if latent in split else "",
            "best_epoch": best_i + 1,
            "best_val_nmse": best_v,
            "xx_at_best": r["xx"][best_i],
            "last_val_nmse": r["nmse"][-1],
            "pca_cross": PCA_CROSS.get(int(round(ratio))),
            "log": r["path"],
        })

    any_cont = bool(split)
    head = f"\n{'compression':>11} {'epochs':>6} "
    if any_cont:
        head += f"{'best <=' + str(max(split.values())):>10} "
    head += f"{'best NMSE':>10} {'@epoch':>6} {'last NMSE':>10} {'PCA cross':>10}"
    print(head)
    for row in rows:
        pca = f"{row['pca_cross']:.4f}" if row["pca_cross"] is not None else "-"
        line = f"{row['compression']:>11} {row['epochs']:>6} "
        if any_cont:
            b = row["best_before_continuation"]
            line += f"{b:>10.4f} " if b != "" else f"{'-':>10} "
        line += (f"{row['best_val_nmse']:>10.4f} {row['best_epoch']:>6} "
                 f"{row['last_val_nmse']:>10.4f} {pca:>10}")
        print(line)
    if any_cont:
        print("\nImprovement from the continuation (best NMSE):")
        for row in rows:
            if row["best_before_continuation"] != "":
                a, b = row["best_before_continuation"], row["best_val_nmse"]
                print(f"  {row['compression']:>4}: {a:.4f} -> {b:.4f}  ({100 * (a - b) / a:.1f}% lower)")
        missing = [f"{ratio_of(l):g}x" for l in runs if l not in split]
        if missing:
            print("  no continuation for:", ", ".join(missing), "(shown with their base run only)")

    with open(out / "summary.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # 1) training curves
    fig, ax = plt.subplots(figsize=(9, 5))
    for row in rows:
        r = runs[row["latent_dim"]]
        ax.plot(range(1, len(r["nmse"]) + 1), r["nmse"],
                label=f"{row['compression']} (latent {row['latent_dim']}x16)")
    if any_cont:
        for x in sorted(set(split.values())):
            ax.axvline(x + 0.5, color="gray", linestyle="--", linewidth=1)
            ax.annotate("cosine LR decay from here", (x + 0.5, 1), xycoords=("data", "axes fraction"),
                        xytext=(4, -14), textcoords="offset points", fontsize=8, color="gray")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation NMSE (held-out sky)")
    ax.set_yscale("log")
    ax.set_title("Per-baseline autoencoder: training curves by compression ratio")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "curves.png", dpi=150)
    plt.close(fig)

    # 2) rate-distortion: best NMSE vs compression, AE vs PCA
    fig, ax = plt.subplots(figsize=(7, 5))
    ratios = [ratio_of(row["latent_dim"]) for row in rows]
    label = "per-baseline autoencoder" + (" (with continuation)" if any_cont else "")
    ax.plot(ratios, [row["best_val_nmse"] for row in rows], "o-", linewidth=2, label=label)
    for x, row in zip(ratios, rows):
        ax.annotate(f"{row['best_val_nmse']:.3f}", (x, row["best_val_nmse"]),
                    textcoords="offset points", xytext=(0, -15 if any_cont else 8), ha="center")
    if any_cont:
        before = [row["best_before_continuation"] if row["best_before_continuation"] != ""
                  else row["best_val_nmse"] for row in rows]
        ax.plot(ratios, before, "o--", color="tab:blue", alpha=0.45,
                label=f"before continuation ({max(split.values())} epochs)")
        for x, v, row in zip(ratios, before, rows):
            if row["best_before_continuation"] != "":
                ax.annotate(f"{v:.3f}", (x, v), textcoords="offset points", xytext=(0, 8),
                            ha="center", fontsize=8, alpha=0.7)
    pca_x = sorted(PCA_CROSS)
    ax.plot(pca_x, [PCA_CROSS[k] for k in pca_x], "s--", color="gray", label="PCA fitted on another sky")
    ax.set_xscale("log", base=2)
    ax.set_xticks(pca_x)
    ax.set_xticklabels([f"{k}x" for k in pca_x])
    ax.set_yscale("log")
    ax.margins(y=0.12)
    ax.set_xlabel("Compression ratio")
    ax.set_ylabel("Best validation NMSE (held-out sky, lower is better)")
    ax.set_title("Reconstruction error vs compression")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "rate_distortion.png", dpi=150)
    plt.close(fig)

    print("\nFigures and summary.csv in", out.resolve())


if __name__ == "__main__":
    main()