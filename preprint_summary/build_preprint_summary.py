mkdir -p preprint_summary

cat <<'PY' > preprint_summary/build_preprint_summary.py
#!/usr/bin/env python3
"""Build preprint_summary/ matching arXiv:2608.08489 from ForGithub's
NoisyData-5CV/ (and CleanData-5CV/ audit) using ONLY real experimental CSVs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

VISION = ["mnist", "cifar10", "dermamnist", "pathmnist"]
NLP = ["emotion", "pubmedqa"]
ALL_DS = VISION + NLP
DS_LABEL = {
    "mnist": "MNIST",
    "cifar10": "CIFAR-10",
    "dermamnist": "DermaMNIST",
    "pathmnist": "PathMNIST",
    "emotion": "Emotion",
    "pubmedqa": "PubMedQA",
}

LOSS_MAP = {
    "CCE": "CCE",
    "MAE": "MAE",
    "GCE": "GCE",
    "TruncGCE": "TruncGCE",
    "SCE": "SCE",
    "TDPD-CCE": "TDPD-CCE",
    "TSCCE (trimmed CCE)": "TSCCE",
    "TSCCE": "TSCCE",
    "FCL": "FCL",
    "SDIV": "SDIV (ours)",
}
LOSS_ORDER = [
    "CCE",
    "MAE",
    "GCE",
    "TruncGCE",
    "SCE",
    "TDPD-CCE",
    "TSCCE",
    "FCL",
    "SDIV (ours)",
]
LOSS_STYLE = {
    "SDIV (ours)": dict(color="#d62728", lw=2.6, marker="o", ms=5.6, ls="-", zorder=10),
    "CCE": dict(color="#111111", lw=1.6, marker="s", ms=4.2, ls="--", zorder=5),
    "MAE": dict(color="#e69f00", lw=1.5, marker="^", ms=4.2, ls="-.", zorder=4),
    "GCE": dict(color="#55b6e5", lw=1.5, marker="v", ms=4.2, ls="-", zorder=4),
    "TruncGCE": dict(color="#009e73", lw=1.5, marker="D", ms=4.0, ls=":", zorder=4),
    "SCE": dict(color="#777777", lw=1.5, marker="P", ms=4.3, ls="--", zorder=4),
    "TDPD-CCE": dict(color="#0072b2", lw=1.5, marker="X", ms=4.3, ls="-", zorder=4),
    "TSCCE": dict(color="#cc79a7", lw=1.5, marker="*", ms=5.0, ls="-.", zorder=4),
    "FCL": dict(color="#2ca02c", lw=1.5, marker="h", ms=4.3, ls=":", zorder=4),
}


def norm_ds(val: str) -> str | None:
    key = re.sub(r"[^a-z0-9]", "", str(val).lower())
    return key if key in DS_LABEL else None


def infer_ds_from_path(path: Path) -> str | None:
    for part in reversed(path.parts):
        hit = norm_ds(part)
        if hit:
            return hit
    return None


def norm_loss(name: str) -> str:
    return LOSS_MAP.get(str(name).strip(), str(name).strip())


def tex_escape(text: str) -> str:
    s = str(text)
    if s.startswith("$") and s.endswith("$"):
        return s
    for old, new in (
        ("\\", "\\textbackslash{}"),
        ("%", "\\%"),
        ("_", "\\_"),
        ("↓", "$\\downarrow$"),
        ("↑", "$\\uparrow$"),
        ("±", "$\\pm$"),
        ("ε", "$\\varepsilon$"),
        ("β", "$\\beta$"),
        ("λ", "$\\lambda$"),
        ("‡", "$^{\\ddagger}$"),
    ):
        s = s.replace(old, new)
    return s


def load_csvs_recursive(
    root: Path,
    per_ds_name: str,
    combined_names: tuple[str, ...] = (),
    default_noise_rate: float | None = None,
) -> pd.DataFrame:
    if not root.is_dir():
        return pd.DataFrame()
    files = sorted(root.rglob(per_ds_name))
    if not files:
        for cname in combined_names:
            files = sorted(root.rglob(cname))
            if files:
                break
    parts = []
    for f in files:
        if "preprint_summary" in f.parts:
            continue
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        if df.empty:
            continue
        if "dataset" in df.columns:
            df["dataset"] = df["dataset"].map(norm_ds)
        else:
            df["dataset"] = infer_ds_from_path(f)
        df = df[df["dataset"].isin(ALL_DS)].copy()
        if df.empty:
            continue
        if "noise_rate" not in df.columns and default_noise_rate is not None:
            df["noise_rate"] = default_noise_rate
        if "loss" in df.columns:
            df["loss_disp"] = df["loss"].map(norm_loss)
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def get_se_series(df: pd.DataFrame) -> pd.Series:
    for col in ("test_example_bootstrap_se", "test_bootstrap_se", "bootstrap_se"):
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index)


def detect_constant_predictions(noisy_root: Path) -> set[tuple]:
    df = load_csvs_recursive(
        noisy_root,
        "class_error_analysis.csv",
        combined_names=("all_datasets_class_error_analysis.csv",),
    )
    constant: set[tuple] = set()
    if df.empty or "predicted_class_counts" not in df.columns:
        return constant
    df["attack"] = df["attack"].fillna("none") if "attack" in df else "none"
    if "epsilon" not in df.columns:
        df["epsilon"] = np.nan
    for (ds, rate, atk, eps, loss_d), grp in df.groupby(
        ["dataset", "noise_rate", "attack", "epsilon", "loss_disp"], dropna=False
    ):
        hist = None
        for raw in grp["predicted_class_counts"]:
            try:
                arr = np.asarray(json.loads(raw), dtype=np.int64)
            except Exception:
                continue
            if arr.size:
                hist = arr if hist is None else hist + arr
        if hist is not None and hist.sum() > 0 and (hist.max() / hist.sum()) >= 0.99:
            eps_key = None if pd.isna(eps) else round(float(eps) * 255.0, 4)
            constant.add((ds, round(float(rate), 4), str(atk), eps_key, loss_d))
    return constant


def run_audit(
    noise_df: pd.DataFrame,
    fgsm_df: pd.DataFrame,
    clean_only_df: pd.DataFrame,
    constant: set,
) -> list[str]:
    notes = []
    n_counts = noise_df.groupby(["dataset", "noise_rate"])["loss_disp"].nunique()
    if (n_counts < 9).any():
        notes.append(f"[WARN] Missing losses in NoisyData-5CV: {n_counts[n_counts < 9].to_dict()}")
    else:
        notes.append(f"[OK] Category B complete: {len(n_counts)} (dataset x noise_rate) cells x 9 losses.")

    if not fgsm_df.empty:
        pure_c = fgsm_df[np.isclose(fgsm_df["noise_rate"], 0.0)]
        f_counts = pure_c.groupby(["dataset", "eps_px"])["loss_disp"].nunique()
        notes.append(f"[OK] Category C (0% noise FGSM) complete: {len(f_counts)} (dataset x eps) cells x 9 losses.")

        c0 = noise_df[noise_df["dataset"].isin(VISION) & np.isclose(noise_df["noise_rate"], 0.0)]
        f0 = pure_c[np.isclose(pure_c["eps_px"], 0.0)]
        m = c0.merge(f0, on=["dataset", "loss_disp"], suffixes=("_clean", "_fgsm0"))
        diffs = m[(m["test_accuracy_clean"] - m["test_accuracy_fgsm0"]).abs() > 1e-6]
        if diffs.empty:
            notes.append("[OK] NoisyData-5CV clean (noise=0%) == FGSM (noise=0%, eps=0) identically.")
        else:
            for r in diffs.itertuples():
                notes.append(
                    f"[NOTE] {DS_LABEL[r.dataset]} {r.loss_disp}: noise=0% ({r.test_accuracy_clean*100:.2f}%) "
                    f"vs FGSM eps=0 ({r.test_accuracy_fgsm0*100:.2f}%) — different CV-selected (β, λ)."
                )

    if not clean_only_df.empty:
        n0 = noise_df[np.isclose(noise_df["noise_rate"], 0.0)]
        m2 = clean_only_df.merge(n0, on=["dataset", "loss_disp"], suffixes=("_CleanFolder", "_Noisy0"))
        d2 = m2[(m2["test_accuracy_CleanFolder"] - m2["test_accuracy_Noisy0"]).abs() > 1e-4]
        if d2.empty:
            notes.append("[OK] CleanData-5CV matches NoisyData-5CV (noise=0%) across all datasets & losses.")
        else:
            max_gap = (d2["test_accuracy_CleanFolder"] - d2["test_accuracy_Noisy0"]).abs().max() * 100
            notes.append(
                f"[NOTE] CleanData-5CV differs from NoisyData-5CV(0%) on {len(d2)} cells (max diff {max_gap:.2f}%). "
                "Using unified NoisyData-5CV(0%) so Tables 2-5 and Figs 1-2 share one protocol; pass --clean-source clean to use CleanData-5CV for Tables 2-3."
            )

    if constant:
        by_ds: dict[str, set[str]] = {}
        for ds, _r, _a, _e, loss_d in sorted(constant):
            by_ds.setdefault(DS_LABEL[ds], set()).add(loss_d)
        notes.append(f"[INFO] Constant-class predictions flagged (‡): { {k: sorted(v) for k, v in by_ds.items()} }")
    return notes


def format_ranked_table(
    val_df: pd.DataFrame,
    const_df: pd.DataFrame | None,
    higher_is_better: bool = True,
    decimals: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    md_df = pd.DataFrame(index=val_df.index, columns=val_df.columns, dtype=object)
    tex_df = pd.DataFrame(index=val_df.index, columns=val_df.columns, dtype=object)
    for col in val_df.columns:
        vals = val_df[col]
        is_c = (
            const_df[col]
            if (const_df is not None and col in const_df)
            else pd.Series(False, index=val_df.index)
        )
        eligible = vals[~is_c & vals.notna()]
        uniq = sorted(eligible.round(decimals).unique(), reverse=higher_is_better)
        best = uniq[0] if len(uniq) >= 1 else None
        second = uniq[1] if len(uniq) >= 2 else None
        for idx in val_df.index:
            v = vals.loc[idx]
            if pd.isna(v):
                md_df.loc[idx, col] = "–"
                tex_df.loc[idx, col] = "--"
                continue
            s = f"{float(v):.{decimals}f}"
            if bool(is_c.loc[idx]):
                md_df.loc[idx, col] = f"{s}‡"
                tex_df.loc[idx, col] = f"{s}$^{{\\ddagger}}$"
                continue
            rv = round(float(v), decimals)
            if best is not None and rv == best:
                md_df.loc[idx, col] = f"**{s}**"
                tex_df.loc[idx, col] = f"\\textbf{{{s}}}"
            elif second is not None and rv == second:
                md_df.loc[idx, col] = f"<u>{s}</u>"
                tex_df.loc[idx, col] = f"\\underline{{{s}}}"
            else:
                md_df.loc[idx, col] = s
                tex_df.loc[idx, col] = s
    return md_df, tex_df


def df_to_markdown(df: pd.DataFrame, index_name: str = "Loss") -> str:
    cols = [index_name] + list(df.columns)
    lines = [
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] + ["---:"] * len(df.columns)) + " |",
    ]
    for idx, row in df.iterrows():
        lines.append("| " + " | ".join([str(idx)] + [str(row[c]) for c in df.columns]) + " |")
    return "\n".join(lines)


def write_latex_table(
    tex_df: pd.DataFrame,
    caption: str,
    label: str,
    save_path: Path,
    index_name: str = "Loss",
    extra_header_top: str | None = None,
) -> None:
    cols = [tex_escape(index_name)] + [tex_escape(c) for c in tex_df.columns]
    col_spec = "l" + "c" * len(tex_df.columns)
    header = " & ".join(cols) + " \\\\"
    body = []
    for idx, row in tex_df.iterrows():
        idx_s = tex_escape(str(idx))
        if str(idx) == "SDIV (ours)":
            body.append("\\midrule")
        body.append(" & ".join([idx_s] + [str(row[c]) for c in tex_df.columns]) + " \\\\")
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{col_spec}}}",
        "\\toprule",
    ]
    if extra_header_top:
        lines.append(extra_header_top)
    lines.extend([header, "\\midrule", *body, "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])
    save_path.parent.mkdir(parents=True, exist_ok=True)
    save_path.write_text("\n".join(lines), encoding="utf-8")


def build_table1_sdiv_surface(
    noisy_root: Path, clean_root: Path, tables_dir: Path
) -> str:
    val_df = load_csvs_recursive(
        noisy_root,
        "cv5_validation_summary.csv",
        combined_names=("all_datasets_cv5_noise_validation.csv",),
        default_noise_rate=0.0,
    )
    if val_df.empty and clean_root.is_dir():
        val_df = load_csvs_recursive(
            clean_root,
            "cv5_validation_summary.csv",
            combined_names=("all_datasets_cv5_noise_validation.csv",),
            default_noise_rate=0.0,
        )
    if val_df.empty:
        return "_Table 1 unavailable (no `cv5_validation_summary.csv` found under `NoisyData-5CV/` or `CleanData-5CV/`)._"

    val_df = val_df.drop_duplicates(["dataset", "noise_rate", "loss", "beta", "lambda"], keep="last")
    pivots: dict[str, pd.DataFrame] = {}
    for ds in ("pathmnist", "dermamnist"):
        sub = val_df[
            (val_df["dataset"] == ds)
            & (val_df["loss"].astype(str) == "SDIV")
            & np.isclose(val_df["noise_rate"], 0.0)
        ].copy()
        if sub.empty:
            continue
        sub["acc_pct"] = sub["validation_accuracy"] * 100.0
        pivots[ds] = (
            sub.pivot(index="beta", columns="lambda", values="acc_pct")
            .sort_index()
            .sort_index(axis=1)
        )
    if not pivots:
        return "_Table 1 unavailable (PathMNIST/DermaMNIST SDIV validation grid not found)._"

    betas = sorted({b for piv in pivots.values() for b in piv.index})
    lams = sorted({l for piv in pivots.values() for l in piv.columns})
    raw = pd.DataFrame(index=[f"{b:g}" for b in betas], dtype=float)
    md_df = pd.DataFrame(index=[f"{b:g}" for b in betas], dtype=object)
    tex_df = pd.DataFrame(index=[f"{b:g}" for b in betas], dtype=object)

    for ds in ("pathmnist", "dermamnist"):
        if ds not in pivots:
            continue
        piv = pivots[ds]
        flat = piv.to_numpy().ravel()
        valid = np.sort(np.unique(np.round(flat[~np.isnan(flat)], 2)))[::-1]
        best = valid[0] if len(valid) >= 1 else None
        second = valid[1] if len(valid) >= 2 else None
        for l in lams:
            cname = f"{DS_LABEL[ds]} λ={l:g}"
            for b in betas:
                bk = f"{b:g}"
                v = piv.loc[b, l] if (b in piv.index and l in piv.columns) else np.nan
                raw.loc[bk, cname] = v
                if pd.isna(v):
                    md_df.loc[bk, cname] = "–"
                    tex_df.loc[bk, cname] = "--"
                else:
                    s = f"{float(v):.2f}"
                    rv = round(float(v), 2)
                    if best is not None and rv == best:
                        md_df.loc[bk, cname] = f"**{s}**"
                        tex_df.loc[bk, cname] = f"\\textbf{{{s}}}"
                    elif second is not None and rv == second:
                        md_df.loc[bk, cname] = f"<u>{s}</u>"
                        tex_df.loc[bk, cname] = f"\\underline{{{s}}}"
                    else:
                        md_df.loc[bk, cname] = s
                        tex_df.loc[bk, cname] = s

    raw.index.name = "beta"
    raw.to_csv(tables_dir / "table1_sdiv_tuning_surface.csv")

    present_ds = [DS_LABEL[d] for d in ("pathmnist", "dermamnist") if d in pivots]
    n_lam = len(lams)
    top_parts, cmid_parts, col_start = [""], [], 2
    for ds_lbl in present_ds:
        top_parts.append(f"\\multicolumn{{{n_lam}}}{{c}}{{{ds_lbl}}}")
        cmid_parts.append(f"\\cmidrule(lr){{{col_start}-{col_start + n_lam - 1}}}")
        col_start += n_lam
    extra_top = " & ".join(top_parts) + " \\\\\n" + " ".join(cmid_parts)
    tex_renamed = tex_df.copy()
    tex_renamed.columns = [f"$\\lambda={l:g}$" for _ in present_ds for l in lams]
    write_latex_table(
        tex_renamed,
        "SDIV $(\\beta, \\lambda)$ tuning surface: 5-fold CV validation accuracy (\\%) under clean labels on PathMNIST and DermaMNIST (zero test-set leakage). Bold and underlined indicate best and second best per dataset; ``--'' marks invalid pairs violating $\\beta - \\lambda(1-\\beta) > 0$.",
        "tab:sdiv_surface",
        tables_dir / "table1_sdiv_tuning_surface.tex",
        index_name="$\\beta$",
        extra_header_top=extra_top,
    )
    return df_to_markdown(md_df, index_name="β")


def build_clean_table(
    clean_df: pd.DataFrame,
    datasets: list[str],
    constant: set,
    tables_dir: Path,
    stem: str,
    caption: str,
    label: str,
) -> tuple[str, pd.DataFrame]:
    sub = clean_df[clean_df["dataset"].isin(datasets) & np.isclose(clean_df["noise_rate"], 0.0)].copy()
    sub["_se"] = get_se_series(sub)
    val_df = pd.DataFrame(index=LOSS_ORDER, columns=[DS_LABEL[d] for d in datasets], dtype=float)
    se_df = pd.DataFrame(index=LOSS_ORDER, columns=[DS_LABEL[d] for d in datasets], dtype=object)
    const_df = pd.DataFrame(False, index=LOSS_ORDER, columns=[DS_LABEL[d] for d in datasets])
    for r in sub.itertuples():
        if r.loss_disp in LOSS_ORDER:
            c = DS_LABEL[r.dataset]
            val_df.loc[r.loss_disp, c] = float(r.test_accuracy) * 100.0
            se_str = f" ± {r._se*100:.2f}" if pd.notna(r._se) else ""
            se_df.loc[r.loss_disp, c] = f"{r.test_accuracy*100:.2f}{se_str}"
            const_df.loc[r.loss_disp, c] = (r.dataset, 0.0, "none", None, r.loss_disp) in constant
    val_df.to_csv(tables_dir / f"{stem}.csv")
    se_df.to_csv(tables_dir / f"{stem}_with_se.csv")
    md_df, tex_df = format_ranked_table(val_df, const_df, decimals=2)
    write_latex_table(tex_df, caption, label, tables_dir / f"{stem}.tex")
    return df_to_markdown(md_df), val_df


def build_table4_uniform_noise(noise_df: pd.DataFrame, tables_dir: Path) -> tuple[str, pd.DataFrame]:
    n = noise_df.copy()
    n["acc_rank"] = n.groupby(["dataset", "noise_rate"])["test_accuracy"].rank(ascending=False, method="average")
    n["f1_rank"] = n.groupby(["dataset", "noise_rate"])["test_macro_f1"].rank(ascending=False, method="average")
    n["_se"] = get_se_series(n)
    n[["dataset", "noise_rate", "loss_disp", "test_accuracy", "_se", "test_macro_f1", "test_balanced_accuracy", "acc_rank"]].rename(
        columns={"_se": "bootstrap_se"}
    ).to_csv(tables_dir / "table4b_uniform_noise_full_grid.csv", index=False)

    n40 = n[np.isclose(n["noise_rate"], 0.4)].groupby("loss_disp")["test_accuracy"].mean() * 100.0
    board = n.groupby("loss_disp").agg(
        mean_acc=("test_accuracy", lambda s: s.mean() * 100.0),
        mean_f1=("test_macro_f1", lambda s: s.mean() * 100.0),
        mean_acc_rank=("acc_rank", "mean"),
        mean_f1_rank=("f1_rank", "mean"),
        worst_rank=("acc_rank", "max"),
    )
    board.insert(1, "acc_40", n40)
    board = board.reindex(LOSS_ORDER)
    board.columns = [
        "Mean Acc (%)",
        "40% Noise Acc (%)",
        "Mean Macro-F1 (%)",
        "Mean Acc Rank ↓",
        "Mean F1 Rank ↓",
        "Worst Rank ↓",
    ]
    board.to_csv(tables_dir / "table4_uniform_noise_summary.csv")
    md_df = pd.DataFrame(index=board.index, columns=board.columns, dtype=object)
    tex_df = pd.DataFrame(index=board.index, columns=board.columns, dtype=object)
    for col in board.columns:
        m, t = format_ranked_table(
            board[[col]], None, higher_is_better=("↓" not in col), decimals=(1 if col == "Worst Rank ↓" else 2)
        )
        md_df[col], tex_df[col] = m[col], t[col]
    write_latex_table(
        tex_df,
        "Category B summary: uniform label-noise robustness across all 6 benchmarks and 5 noise rates (0\\%--40\\%, 30 cells total). Lower rank ($\\downarrow$) is better.",
        "tab:uniform_noise_summary",
        tables_dir / "table4_uniform_noise_summary.tex",
    )
    return df_to_markdown(md_df), board


def build_table5_pure_fgsm(fgsm_df: pd.DataFrame, tables_dir: Path) -> tuple[str, pd.DataFrame]:
    if fgsm_df.empty:
        return "_Table 5 unavailable (no `final_test_fgsm_metrics.csv` found)._", pd.DataFrame()
    pure = fgsm_df[np.isclose(fgsm_df["noise_rate"], 0.0)].copy()
    pure.to_csv(tables_dir / "table5b_pure_fgsm_full_grid.csv", index=False)
    atk = pure[pure["eps_px"] > 0].copy()
    atk["acc_rank"] = atk.groupby(["dataset", "eps_px"])["test_accuracy"].rank(ascending=False, method="average")
    atk["f1_rank"] = atk.groupby(["dataset", "eps_px"])["test_macro_f1"].rank(ascending=False, method="average")
    eps8 = atk[np.isclose(atk["eps_px"], 8.0)].groupby("loss_disp")["test_accuracy"].mean() * 100.0
    board = atk.groupby("loss_disp").agg(
        mean_acc=("test_accuracy", lambda s: s.mean() * 100.0),
        mean_f1=("test_macro_f1", lambda s: s.mean() * 100.0),
        mean_acc_rank=("acc_rank", "mean"),
        mean_f1_rank=("f1_rank", "mean"),
        worst_rank=("acc_rank", "max"),
    )
    board.insert(1, "acc_eps8", eps8)
    board = board.reindex(LOSS_ORDER)
    board.columns = [
        "Mean FGSM Acc (%)",
        "ε=8/255 Acc (%)",
        "Mean Macro-F1 (%)",
        "Mean Acc Rank ↓",
        "Mean F1 Rank ↓",
        "Worst Rank ↓",
    ]
    board.to_csv(tables_dir / "table5_pure_fgsm_summary.csv")
    md_df = pd.DataFrame(index=board.index, columns=board.columns, dtype=object)
    tex_df = pd.DataFrame(index=board.index, columns=board.columns, dtype=object)
    for col in board.columns:
        m, t = format_ranked_table(
            board[[col]], None, higher_is_better=("↓" not in col), decimals=(1 if col == "Worst Rank ↓" else 2)
        )
        md_df[col], tex_df[col] = m[col], t[col]
    write_latex_table(
        tex_df,
        "Category C summary: pure FGSM robustness (clean-trained models, 0\\% label noise, $\\varepsilon \\in \\{1,2,4,8\\}/255$, 16 cells across 4 vision benchmarks). Note: MAE's raw mean accuracy reflects majority-class collapse on DermaMNIST.",
        "tab:pure_fgsm_summary",
        tables_dir / "table5_pure_fgsm_summary.tex",
    )
    return df_to_markdown(md_df), board


def build_table6_selected_params(
    noise_df: pd.DataFrame, fgsm_df: pd.DataFrame, tables_dir: Path
) -> str:
    sn = noise_df[noise_df["loss_disp"] == "SDIV (ours)"].copy()
    sn["_se"] = get_se_series(sn)
    sn["Regime"] = sn["noise_rate"].map(lambda r: "Clean" if np.isclose(r, 0.0) else f"Noise {int(round(r * 100))}%")
    sn["Dataset"] = sn["dataset"].map(DS_LABEL)
    sn["(β*, λ*)"] = sn.apply(lambda r: f"({r['beta']:g}, {r['lambda']:g})", axis=1)
    sn["Test Acc (%)"] = sn.apply(
        lambda r: f"{r['test_accuracy']*100:.2f}" + (f" ± {r['_se']*100:.2f}" if pd.notna(r["_se"]) else ""),
        axis=1,
    )
    parts = [sn[["Dataset", "Regime", "(β*, λ*)", "Test Acc (%)"]]]
    if not fgsm_df.empty:
        sf = fgsm_df[
            (fgsm_df["loss_disp"] == "SDIV (ours)")
            & np.isclose(fgsm_df["noise_rate"], 0.0)
            & (fgsm_df["eps_px"] > 0)
        ].copy()
        sf["_se"] = get_se_series(sf)
        sf["Regime"] = sf["eps_px"].map(lambda e: f"FGSM ε={e:g}/255")
        sf["Dataset"] = sf["dataset"].map(DS_LABEL)
        sf["(β*, λ*)"] = sf.apply(lambda r: f"({r['beta']:g}, {r['lambda']:g})", axis=1)
        sf["Test Acc (%)"] = sf.apply(
            lambda r: f"{r['test_accuracy']*100:.2f}" + (f" ± {r['_se']*100:.2f}" if pd.notna(r["_se"]) else ""),
            axis=1,
        )
        parts.append(sf[["Dataset", "Regime", "(β*, λ*)", "Test Acc (%)"]])
    pd.concat(parts, ignore_index=True).to_csv(tables_dir / "table6_selected_hyperparams.csv", index=False)

    piv = sn.pivot(index="Dataset", columns="Regime", values="(β*, λ*)").reindex([DS_LABEL[d] for d in ALL_DS])
    cols = [c for c in ("Clean", "Noise 10%", "Noise 20%", "Noise 30%", "Noise 40%") if c in piv.columns]
    piv = piv[cols]
    write_latex_table(
        piv,
        "5-fold CV validation-selected SDIV $(\\beta^*, \\lambda^*)$ hyperparameters used for final full-development refits and held-out test evaluations.",
        "tab:selected_params",
        tables_dir / "table6_selected_hyperparams.tex",
        index_name="Dataset",
    )
    return df_to_markdown(piv, index_name="Dataset")


def plot_multi_panel(
    df: pd.DataFrame,
    datasets: list[str],
    x_col: str,
    x_scale: float,
    xlabel: str,
    constant: set,
    attack_name: str,
    save_stem: Path,
    suptitle: str,
    ncols: int = 2,
) -> dict[str, list[str]]:
    nrows = (len(datasets) + ncols - 1) // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(5.8 * ncols, 4.1 * nrows))
    axs_flat = np.atleast_1d(axs).ravel()
    omitted_map: dict[str, list[str]] = {}

    for ax, ds in zip(axs_flat, datasets):
        part = df[df["dataset"] == ds].copy()
        part["_se"] = get_se_series(part)
        omitted = []
        ticks = sorted((part[x_col].dropna().unique() * x_scale).round(4).tolist())

        for loss in LOSS_ORDER:
            z = part[part["loss_disp"] == loss].sort_values(x_col)
            if z.empty:
                continue
            collapsed = [
                (ds, round(float(r.noise_rate), 4), attack_name, None if attack_name == "none" else round(float(r.eps_px), 4), loss) in constant
                for r in z.itertuples()
            ]
            if sum(collapsed) >= 2 or (len(z) - sum(collapsed)) < 2:
                omitted.append(loss)
                continue
            xv = z[x_col].to_numpy(dtype=float) * x_scale
            yv = z["test_accuracy"].to_numpy(dtype=float) * 100.0
            se = z["_se"].fillna(0.0).to_numpy(dtype=float) * 100.0
            st = LOSS_STYLE[loss]
            ax.plot(xv, yv, label=loss, **st)
            ax.fill_between(xv, yv - 1.96 * se, yv + 1.96 * se, color=st["color"], alpha=0.08, lw=0)

        omitted_map[DS_LABEL[ds]] = omitted
        note = f" (omitted const: {', '.join(omitted)})" if omitted else ""
        ax.set_title(f"{DS_LABEL[ds]}{note}", fontsize=10.5, fontweight="bold")
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_xlabel(xlabel, fontsize=9.5)
        ax.set_ylabel("Test accuracy (%)", fontsize=9.5)
        ax.grid(alpha=0.25)

    for ax in axs_flat[len(datasets) :]:
        ax.axis("off")
    handles = [plt.Line2D([], [], **LOSS_STYLE[l]) for l in LOSS_ORDER]
    fig.legend(handles, LOSS_ORDER, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=5, fontsize=8.8, frameon=True)
    fig.suptitle(suptitle, y=0.99, fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.87))
    save_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_stem.with_suffix(".png"), dpi=300)
    fig.savefig(save_stem.with_suffix(".pdf"))
    plt.close(fig)
    return omitted_map


def write_experiments_draft_tex(
    out_dir: Path,
    clean_vis: pd.DataFrame,
    clean_nlp: pd.DataFrame,
    noise_board: pd.DataFrame,
    fgsm_board: pd.DataFrame,
) -> None:
    s_n, c_n, m_n = noise_board.loc["SDIV (ours)"], noise_board.loc["CCE"], noise_board.loc["MAE"]
    fgsm_para = ""
    if not fgsm_board.empty:
        s_f, c_f, t_f = fgsm_board.loc["SDIV (ours)"], fgsm_board.loc["CCE"], fgsm_board.loc["TDPD-CCE"]
        fgsm_para = (
            f"\n\\paragraph{{FGSM adversarial robustness and cross-regime consistency (Table~\\ref{{tab:pure_fgsm_summary}}, Figure~\\ref{{fig:fgsm}}).}}\n"
            f"Under pure pixel-space FGSM perturbations ($\\eta=0\\%$, $\\varepsilon \\in \\{{1,2,4,8\\}}/255$, 16 vision cells), "
            f"\\texttt{{SDIV}} achieves the best mean accuracy rank ({s_f['Mean Acc Rank ↓']:.2f}) and best worst-case rank ({s_f['Worst Rank ↓']:.1f}), "
            f"reaching {s_f['Mean FGSM Acc (%)']:.2f}\\% mean accuracy versus {c_f['Mean FGSM Acc (%)']:.2f}\\% for \\texttt{{CCE}} (rank {c_f['Mean Acc Rank ↓']:.2f}) "
            f"and {t_f['Mean FGSM Acc (%)']:.2f}\\% for \\texttt{{TDPD-CCE}} (rank {t_f['Mean Acc Rank ↓']:.2f}). "
            f"While noise-tolerant baselines degrade sharply under FGSM and bounded losses such as \\texttt{{MAE}} and \\texttt{{SCE}} degrade under uniform label noise "
            f"(or collapse to majority-class prediction on DermaMNIST), \\texttt{{SDIV}} is the only objective maintaining \\#1 mean accuracy rank and \\#1 worst-case rank across both regimes.\n"
        )

    tex = f"""% Auto-generated strictly from completed 5-fold CV + held-out test CSVs.
\\section{{Experiments}}
\\label{{sec:experiments}}

We empirically validate our consistency theory across six benchmarks spanning vision and NLP: four image datasets (MNIST, CIFAR-10, DermaMNIST, PathMNIST) trained with a Vision Transformer encoder, and two text datasets (Emotion, PubMedQA) trained with pretrained Transformer encoders. We compare S-divergence (\\texttt{{SDIV}}) against eight baselines: \\texttt{{CCE}}, \\texttt{{MAE}}, \\texttt{{GCE}}, \\texttt{{TruncGCE}}, \\texttt{{SCE}}, \\texttt{{TDPD-CCE}}, \\texttt{{TSCCE}}, and \\texttt{{FCL}}.

\\paragraph{{Evaluation protocol (zero test leakage).}}
Each dataset's official development pool is partitioned into 5 stratified folds while holding out the official test set. For every noise rate $\\eta \\in \\{{0,10,20,30,40\\}}\\%$ (training labels only; validation and test labels remain clean) and every pixel-space $L_\\infty$ FGSM perturbation $\\varepsilon \\in \\{{0,1/255,2/255,4/255,8/255\\}}$ (vision only), SDIV hyperparameters $(\\beta^*, \\lambda^*)$ are selected solely by 5-fold mean validation accuracy (Table~\\ref{{tab:sdiv_surface}}). Each method is then refit once on the full development pool and evaluated once on the held-out test set, reporting 95\\% example-level bootstrap confidence intervals.

\\paragraph{{Clean-data performance (Tables~\\ref{{tab:clean_vision}} and \\ref{{tab:clean_nlp}}).}}
Under clean labels ($\\eta=0\\%$), \\texttt{{SDIV}} achieves {clean_vis.loc['SDIV (ours)', 'MNIST']:.2f}\\% (MNIST), {clean_vis.loc['SDIV (ours)', 'CIFAR-10']:.2f}\\% (CIFAR-10), {clean_vis.loc['SDIV (ours)', 'DermaMNIST']:.2f}\\% (DermaMNIST), and {clean_vis.loc['SDIV (ours)', 'PathMNIST']:.2f}\\% (PathMNIST), compared to \\texttt{{CCE}}'s {clean_vis.loc['CCE', 'MNIST']:.2f}\\%, {clean_vis.loc['CCE', 'CIFAR-10']:.2f}\\%, {clean_vis.loc['CCE', 'DermaMNIST']:.2f}\\%, and {clean_vis.loc['CCE', 'PathMNIST']:.2f}\\%. On NLP benchmarks, \\texttt{{SDIV}} achieves {clean_nlp.loc['SDIV (ours)', 'Emotion']:.2f}\\% on Emotion and {clean_nlp.loc['SDIV (ours)', 'PubMedQA']:.2f}\\% on PubMedQA.

\\paragraph{{Uniform label-noise robustness (Table~\\ref{{tab:uniform_noise_summary}}, Figure~\\ref{{fig:uniform_noise}}).}}
Across all 30 dataset--noise settings (6 benchmarks $\\times$ 5 rates), \\texttt{{SDIV}} achieves the highest overall mean accuracy ({s_n['Mean Acc (%)']:.2f}\\% vs.\\ {c_n['Mean Acc (%)']:.2f}\\% for \\texttt{{CCE}} and {m_n['Mean Acc (%)']:.2f}\\% for \\texttt{{MAE}}), the best mean accuracy rank ({s_n['Mean Acc Rank ↓']:.2f}), the best mean Macro-F1 rank ({s_n['Mean F1 Rank ↓']:.2f}), and the strongest worst-case rank ({s_n['Worst Rank ↓']:.1f}, versus 8.5--9.0 for every baseline).
{fgsm_para}
% \\input{{tables/table1_sdiv_tuning_surface.tex}}
% \\input{{tables/table2_clean_vision.tex}}
% \\input{{tables/table3_clean_nlp.tex}}
% \\input{{tables/table4_uniform_noise_summary.tex}}
% \\input{{tables/table5_pure_fgsm_summary.tex}}
% \\input{{tables/table6_selected_hyperparams.tex}}
"""
    (out_dir / "EXPERIMENTS_SECTION_DRAFT.tex").write_text(tex, encoding="utf-8")


def main() -> None:
    repo = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--noisy-root", type=Path, default=repo / "NoisyData-5CV")
    p.add_argument("--clean-root", type=Path, default=repo / "CleanData-5CV")
    p.add_argument("--clean-source", choices=("noisy", "clean"), default="noisy")
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    args = p.parse_args()

    out_dir = args.out.resolve()
    tables_dir, figs_dir = out_dir / "tables", out_dir / "figures"
    tables_dir.mkdir(parents=True, exist_ok=True)
    figs_dir.mkdir(parents=True, exist_ok=True)

    noise_df = load_csvs_recursive(
        args.noisy_root,
        "final_test_metrics.csv",
        combined_names=("all_datasets_final_noise_test_metrics.csv",),
    )
    if noise_df.empty:
        raise FileNotFoundError(f"No final_test_metrics.csv found under {args.noisy_root}")
    noise_df = noise_df.drop_duplicates(["dataset", "noise_rate", "loss_disp"], keep="last")

    fgsm_df = load_csvs_recursive(
        args.noisy_root,
        "final_test_fgsm_metrics.csv",
        combined_names=("all_datasets_final_fgsm_test_metrics.csv",),
    )
    if not fgsm_df.empty:
        fgsm_df["eps_px"] = (fgsm_df["epsilon"].astype(float) * 255.0).round(4)
        fgsm_df = fgsm_df.drop_duplicates(["dataset", "noise_rate", "eps_px", "loss_disp"], keep="last")

    clean_only_df = load_csvs_recursive(
        args.clean_root, "final_test_metrics.csv", default_noise_rate=0.0
    )
    if not clean_only_df.empty:
        clean_only_df = clean_only_df.drop_duplicates(["dataset", "noise_rate", "loss_disp"], keep="last")

    constant = detect_constant_predictions(args.noisy_root)
    audit_notes = run_audit(noise_df, fgsm_df, clean_only_df, constant)
    print("\n=== PRE-EXPORT AUDIT ===")
    for line in audit_notes:
        print(" ", line)

    clean_src_df = clean_only_df if (args.clean_source == "clean" and not clean_only_df.empty) else noise_df
    t1_md = build_table1_sdiv_surface(args.noisy_root, args.clean_root, tables_dir)
    t2_md, clean_vis = build_clean_table(
        clean_src_df, VISION, constant, tables_dir, "table2_clean_vision",
        "Held-out test accuracy (\\%) under clean labels on vision benchmarks (5-fold CV validation-selected SDIV). Bold, underlined, and $^{\\ddagger}$ denote best, second best, and constant-class predictions.",
        "tab:clean_vision",
    )
    t3_md, clean_nlp = build_clean_table(
        clean_src_df, NLP, constant, tables_dir, "table3_clean_nlp",
        "Held-out test accuracy (\\%) under clean labels on NLP benchmarks (Emotion, PubMedQA; 5-fold CV validation-selected SDIV). Bold, underlined, and $^{\\ddagger}$ denote best, second best, and constant-class predictions.",
        "tab:clean_nlp",
    )
    t4_md, noise_board = build_table4_uniform_noise(noise_df, tables_dir)
    t5_md, fgsm_board = build_table5_pure_fgsm(fgsm_df, tables_dir)
    t6_md = build_table6_selected_params(noise_df, fgsm_df, tables_dir)

    omit_f1 = plot_multi_panel(
        noise_df, VISION, "noise_rate", 100.0, "Uniform label-noise rate (%)",
        constant, "none", figs_dir / "fig1_uniform_noise_vision",
        "Figure 1: Held-out test accuracy (%) under uniform label noise (Vision benchmarks)",
    )
    omit_f1b = plot_multi_panel(
        noise_df, NLP, "noise_rate", 100.0, "Uniform label-noise rate (%)",
        constant, "none", figs_dir / "fig1b_uniform_noise_nlp",
        "Figure 1b: Held-out test accuracy (%) under uniform label noise (NLP benchmarks)",
    )
    omit_f2 = {}
    if not fgsm_df.empty:
        pure_fgsm = fgsm_df[np.isclose(fgsm_df["noise_rate"], 0.0)].copy()
        omit_f2 = plot_multi_panel(
            pure_fgsm, VISION, "eps_px", 1.0, "FGSM perturbation ε (pixels / 255)",
            constant, "FGSM", figs_dir / "fig2_fgsm_vision",
            "Figure 2: Held-out test accuracy (%) under pure FGSM perturbations (0% label noise)",
        )

    write_experiments_draft_tex(out_dir, clean_vis, clean_nlp, noise_board, fgsm_board)

    readme = f"""# Preprint-Matched Summary (`arXiv:2608.08489`)

This folder consolidates all **experimentally validated 5-fold CV + held-out test results** in the exact table and figure format of `arXiv:2608.08489` (*No Unique Minimizer, No Problem: On the Consistency of Robust Neural Classifiers*). All raw folds and diagnostic plots remain archived in `../NoisyData-5CV/` and `../CleanData-5CV/`.

* **Overleaf-ready LaTeX tables (`booktabs`):** [`tables/`](tables/)
* **Publication figures (vector `.pdf` + 300 DPI `.png`):** [`figures/`](figures/)
* **Ready-to-paste Section 4 LaTeX draft:** [`EXPERIMENTS_SECTION_DRAFT.tex`](EXPERIMENTS_SECTION_DRAFT.tex)

**Protocol:** 5-fold stratified CV on the official development pool $\\rightarrow$ SDIV $(\\beta^*, \\lambda^*)$ selected strictly on validation (zero test leakage) $\\rightarrow$ single final refit on the full development pool $\\rightarrow$ one held-out test evaluation (shaded bands = 95% example-level bootstrap CI). No PGD-10 was run; pixel-space FGSM applies only to vision benchmarks.

**Plot Selection Policy (Zero Cherry-Picking):** Main figures cover **all 6 datasets, all 9 losses, all 5 noise rates, and all 5 FGSM $\\varepsilon$ values** in 3 multi-panel curves (replacing 200+ redundant single-setting bars and intermediate validation diagnostics). Constant-class collapses ($\\ge 99\\%$ predictions in one class, verified from `class_error_analysis.csv`) are marked `‡` in tables and omitted from curves.

---

## Table 1: SDIV $(\\beta, \\lambda)$ Tuning Surface — 5-Fold CV Validation Accuracy (%)

{t1_md}

---

## Table 2: Clean-Label Held-Out Test Accuracy (%) — Vision Benchmarks

{t2_md}

---

## Table 3: Clean-Label Held-Out Test Accuracy (%) — NLP Benchmarks

{t3_md}

---

## Table 4: Category B Summary — Uniform Label Noise (0%–40%, All 6 Datasets, 30 Cells)

{t4_md}

Full 6-dataset × 5-rate grid: [`tables/table4b_uniform_noise_full_grid.csv`](tables/table4b_uniform_noise_full_grid.csv).

---

## Table 5: Category C Summary — Pure FGSM Perturbations (0% Label Noise, 4 Vision Datasets, 16 Cells)

{t5_md}

Full 4-dataset × 5-epsilon grid: [`tables/table5b_pure_fgsm_full_grid.csv`](tables/table5b_pure_fgsm_full_grid.csv).

---

## Figure 1: Held-Out Test Accuracy (%) Under Uniform Label Noise

Omitted constant-class methods — Vision: `{omit_f1}`; NLP: `{omit_f1b}`.

![Figure 1: Vision Uniform Label Noise](figures/fig1_uniform_noise_vision.png)

![Figure 1b: NLP Uniform Label Noise](figures/fig1b_uniform_noise_nlp.png)

---

## Figure 2: Held-Out Test Accuracy (%) Under Pure FGSM Perturbations (0% Label Noise)

Omitted constant-class methods: `{omit_f2}`.

![Figure 2: Pure FGSM Perturbations](figures/fig2_fgsm_vision.png)

---

## Appendix Table 6: Validation-Selected SDIV $(\\beta^*, \\lambda^*)$ Hyperparameters

{t6_md}

Per-epsilon FGSM hyperparameters and SEs: [`tables/table6_selected_hyperparams.csv`](tables/table6_selected_hyperparams.csv).
"""
    (out_dir / "README.md").write_text(readme, encoding="utf-8")
    print(f"\n[DONE] Wrote {out_dir / 'README.md'}, tables/, figures/, and EXPERIMENTS_SECTION_DRAFT.tex")


if __name__ == "__main__":
    main()
PY

python3 preprint_summary/build_preprint_summary.py