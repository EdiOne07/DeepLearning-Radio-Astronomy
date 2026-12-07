import argparse
import csv
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from compare_compression import PCA_CROSS, INPUT_VALUES, LATENT_POSITIONS, parse_log

RESUME_RE = re.compile(r"RESUME=(\S+)")


def ratio_of(latent):
    return INPUT_VALUES / (latent * LATENT_POSITIONS)


def load_group(paths):
    runs = {}
    for path in sorted(paths):
        r = parse_log(path)
        if r is None:
            print(f"    skipped (no LATENT_DIM or no epochs): {path}")
            continue
        m = RESUME_RE.search(Path(path).read_text(errors="ignore"))
        if m and m.group(1).lower() not in ("none", ""):
            print(f"    WARNING: {path} is a resumed run (RESUME={m.group(1)}); "
                  f"its epochs restart at 1")
        prev = runs.get(r["latent"])
        if prev is None or len(r["nmse"]) >= len(prev["nmse"]):   # tie -> newest job
            runs[r["latent"]] = r
    for latent in sorted(runs, reverse=True):
        r = runs[latent]
        print(f"    {ratio_of(latent):g}x: {Path(r['path']).name} ({len(r['nmse'])} epochs)")
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--group", nargs="+", action="append", required=True,
                        metavar=("LABEL", "LOG"), help="Label followed by that group's logs")
    parser.add_argument("--out-dir", default="compare_figures")
    args = parser.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    groups = []
    for g in args.group:
        if len(g) < 2:
            parser.error(f"--group {g[0]!r} has no log files")
        print(f"{g[0]}:")
        groups.append((g[0], load_group(g[1:])))

    latents = sorted({l for _, runs in groups for l in runs}, reverse=True)   # 4x ... 32x

    # table + csv
    rows = []
    header = f"{'compression':>11}" + "".join(f"{label[:22]:>24}" for label, _ in groups) + f"{'PCA cross':>11}"
    print("\nBest validation NMSE (epoch)\n" + header)
    for latent in latents:
        line = f"{ratio_of(latent):>10g}x"
        for label, runs in groups:
            r = runs.get(latent)
            if r is None:
                line += f"{'-':>24}"
                continue
            i = min(range(len(r["nmse"])), key=lambda k: r["nmse"][k])
            line += f"{r['nmse'][i]:>17.4f} ({i + 1:>3})"
            rows.append({"group": label, "compression": f"{ratio_of(latent):g}x", "latent_dim": latent,
                         "epochs": len(r["nmse"]), "best_epoch": i + 1, "best_val_nmse": r["nmse"][i],
                         "last_val_nmse": r["nmse"][-1], "log": r["path"]})
        pca = PCA_CROSS.get(int(round(ratio_of(latent))))
        line += f"{pca:>11.4f}" if pca is not None else f"{'-':>11}"
        print(line)
    if len(groups) >= 2:
        a_label, a = groups[0]
        b_label, b = groups[-1]
        print(f"\nImprovement {a_label} -> {b_label} (best NMSE):")
        for latent in latents:
            if latent in a and latent in b:
                x, y = min(a[latent]["nmse"]), min(b[latent]["nmse"])
                pct = 100 * (x - y) / x
                print(f"  {ratio_of(latent):>4g}x: {x:.4f} -> {y:.4f}  "
                      f"({abs(pct):.1f}% {'lower' if pct >= 0 else 'HIGHER'})")

    with open(out / "compare.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    styles = ["o--", "o-", "^-", "s-"]

    # 1) rate-distortion
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for k, (label, runs) in enumerate(groups):
        ls = sorted(runs, reverse=True)
        xs = [ratio_of(l) for l in ls]
        ys = [min(runs[l]["nmse"]) for l in ls]
        ax.plot(xs, ys, styles[k % len(styles)], linewidth=2, label=f"autoencoder, {label}")
        for l, x, y in zip(ls, xs, ys):
            # label above the highest group at this ratio, below the others
            highest = y >= max(min(rr[l]["nmse"]) for _, rr in groups if l in rr)
            ax.annotate(f"{y:.3f}", (x, y), textcoords="offset points",
                        xytext=(0, 8 if highest else -15), ha="center", fontsize=9)
    pca_x = sorted(PCA_CROSS)
    ax.plot(pca_x, [PCA_CROSS[x] for x in pca_x], "s:", color="gray", label="PCA fitted on another sky")
    ax.set_xscale("log", base=2)
    ax.set_xticks(pca_x)
    ax.set_xticklabels([f"{x}x" for x in pca_x])
    ax.set_yscale("log")
    ax.set_xlabel("Compression ratio")
    ax.set_ylabel("Best validation NMSE (held-out sky, lower is better)")
    ax.set_title("Reconstruction error vs compression")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "rate_distortion_compare.png", dpi=150)
    plt.close(fig)

    # 2) curves, one panel per ratio
    n = len(latents)
    cols = 2 if n > 1 else 1
    nrows = (n + cols - 1) // cols
    fig, axes = plt.subplots(nrows, cols, figsize=(6 * cols, 3.8 * nrows), squeeze=False)
    for ax, latent in zip(axes.flat, latents):
        for k, (label, runs) in enumerate(groups):
            r = runs.get(latent)
            if r is not None:
                ax.plot(range(1, len(r["nmse"]) + 1), r["nmse"], label=label,
                        linestyle="--" if k == 0 and len(groups) > 1 else "-")
        pca = PCA_CROSS.get(int(round(ratio_of(latent))))
        if pca is not None:
            ax.axhline(pca, color="gray", linestyle=":", label="PCA cross")
        ax.set_title(f"{ratio_of(latent):g}x (latent {latent}x16)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Val NMSE")
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    for ax in list(axes.flat)[n:]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / "curves_compare.png", dpi=150)
    plt.close(fig)

    print("\nFigures and compare.csv in", out.resolve())


if __name__ == "__main__":
    main()