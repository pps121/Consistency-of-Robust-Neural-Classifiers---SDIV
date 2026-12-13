#!/usr/bin/env python3
"""Five-fold uniform-label-noise CV and FGSM evaluation (no PGD).

Uniform noise is applied to training labels only; fold validation labels and
the independent official test labels remain clean. FGSM is pixel-space and is
reported only for image datasets. Text datasets receive the same label-noise
CV, while pixel-space FGSM is explicitly not applicable.

The coordinator schedules independent dataset/fold (or noise-rate shard) workers
across visible GPUs, immediately aggregates/plots/finalizes any dataset once all
5 of its folds complete, and exports combined CSVs, plots, error analyses, and
Excel summaries.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

import numpy as np
import pandas as pd

VISION = ["mnist", "cifar10", "pathmnist", "dermamnist"]
ALL = VISION + ["emotion", "pubmedqa"]
NOISE_RATES = [0.0, 0.1, 0.2, 0.3, 0.4]
FGSM_EPS = [0.0, 1 / 255, 2 / 255, 4 / 255, 8 / 255]
BASELINES = [
    "CCE",
    "FCL",
    "GCE",
    "MAE",
    "SCE",
    "TDPD-CCE",
    "TSCCE (trimmed CCE)",
    "TruncGCE",
]
REVISION = "noise-fgsm-cv-protocol-v1"
# Preserve compatibility with folds written by the pre-fix driver. This is the
# SHA256 of that driver; a helper-only bug fix must not invalidate completed work.
DRIVER_SIGNATURE_SHA256 = (
    "dd1b5a4f5eae210193d0597bb97da781158cc4cef69bd0c0dc527f6418e0c195"
)

FLOAT_KEY_COLS = ("noise_rate", "beta", "lambda", "epsilon")
ERROR_UPSERT_KEYS = ("dataset", "noise_rate", "loss", "attack", "epsilon", "class_id")

LOSS_COLORS = {
    "CCE": "#222222",
    "FCL": "#2ca02c",
    "GCE": "#55b6e5",
    "MAE": "#e69f00",
    "SCE": "#888888",
    "SDIV": "#d62728",
    "TDPD-CCE": "#0072b2",
    "TSCCE (trimmed CCE)": "#cc79a7",
    "TruncGCE": "#009e73",
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_runner(path: Path):
    spec = importlib.util.spec_from_file_location("aaai27_noise_fgsm_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import experiment runner: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def stable_hash(a) -> str:
    return hashlib.sha256(np.asarray(a, dtype=np.int64).tobytes()).hexdigest()


def ordered_text_hash(texts) -> str:
    """Match prepare_cv5_splits.py's order-sensitive text fingerprint exactly."""
    digests = [hashlib.sha256(str(text).encode("utf-8")).hexdigest() for text in texts]
    return hashlib.sha256("".join(digests).encode()).hexdigest()


def kv(v):
    if v is None or pd.isna(v):
        return None
    try:
        return round(float(v), 12)
    except (TypeError, ValueError):
        return str(v)


def safe_slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(text)).strip("_")


def rate_seed_offset(rate: float) -> int:
    return int(round(float(rate) * 100000))


def shard_slug(rate: float) -> str:
    return f"rate_{rate_seed_offset(rate):05d}"


def resolve_default_path(env_var: str, candidates: list[str]) -> str:
    val = os.getenv(env_var)
    if val and Path(val).exists():
        return val
    for cand in candidates:
        if Path(cand).exists():
            return cand
    return val or candidates[0]


def resolve_hf_caches() -> tuple[str, str, str]:
    """Locate populated offline HF datasets and hub model caches."""
    raw_candidates = [
        os.getenv("HF_HOME"),
        "/workspace/orkspace/aaai27_run_retry1/hf-cache",
        "/workspace/aaai27_run_retry1/hf-cache",
        "/workspace/.cache/huggingface",
        str(Path.home() / ".cache" / "huggingface"),
    ]
    candidates: list[Path] = []
    for c in raw_candidates:
        if c:
            p = Path(c)
            if p not in candidates:
                candidates.append(p)

    # 1. Find datasets cache that actually holds offline emotion / pubmedqa data
    datasets_cache: Path | None = None
    env_ds = os.getenv("HF_DATASETS_CACHE")
    ds_dirs = ([Path(env_ds)] if env_ds else []) + [c / "datasets" for c in candidates]
    for d in ds_dirs:
        if d.is_dir() and (any(d.glob("*emotion*")) or any(d.glob("*pubmed*"))):
            datasets_cache = d
            break
    if datasets_cache is None:
        for d in ds_dirs:
            if d.is_dir() and any(d.iterdir()):
                datasets_cache = d
                break

    # 2. Find hub cache that actually holds downloaded model snapshots
    hub_cache: Path | None = None
    env_hub = os.getenv("HUGGINGFACE_HUB_CACHE")
    hub_dirs = ([Path(env_hub)] if env_hub else []) + [c / "hub" for c in candidates]
    for h in hub_dirs:
        if h.is_dir() and any(h.glob("models--*")):
            hub_cache = h
            break
    if hub_cache is None:
        for h in hub_dirs:
            if h.is_dir() and any(h.iterdir()):
                hub_cache = h
                break

    if datasets_cache is not None:
        hf_home = datasets_cache.parent
    elif hub_cache is not None:
        hf_home = hub_cache.parent
    else:
        hf_home = next((c for c in candidates if c.exists()), candidates[0])

    return (
        str(hf_home),
        str(datasets_cache or (hf_home / "datasets")),
        str(hub_cache or (hf_home / "hub")),
    )


def canonicalize_keys(frame: pd.DataFrame, cols=FLOAT_KEY_COLS) -> pd.DataFrame:
    if frame.empty:
        return frame
    out = frame.copy()
    for col in cols:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").round(12)
    return out


def atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        frame.to_csv(f, index=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    data = json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n"
    with tmp.open("w", encoding="utf-8") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def upsert_rows(existing: pd.DataFrame, incoming: pd.DataFrame, keys) -> pd.DataFrame:
    """Idempotently replace rows so a resumed export cannot duplicate errors."""
    if incoming.empty:
        return existing
    if existing.empty:
        return incoming.copy()
    existing = canonicalize_keys(existing)
    incoming = canonicalize_keys(incoming)
    if "attack" in incoming.columns and "attack" not in existing.columns:
        existing["attack"] = "none"
    if "attack" in existing.columns:
        existing["attack"] = existing["attack"].fillna("none")
    if "attack" in incoming.columns:
        incoming["attack"] = incoming["attack"].fillna("none")
    combined = pd.concat([existing, incoming], ignore_index=True)
    use_keys = [k for k in keys if k in combined.columns]
    if use_keys:
        combined = combined.drop_duplicates(use_keys, keep="last")
    return combined


def noise_labels(y, rate, classes, seed, runner):
    # One shared, reproducible realization per fold/rate, reused for every loss.
    y_arr = np.asarray(y, dtype=np.int64)
    if rate == 0:
        return y_arr.copy(), 0
    changed = runner.inject_uniform_label_noise(y_arr, rate, classes, seed)
    return changed, int(np.sum(changed != y_arr))


class LabelOverride:
    """Subset-compatible dataset wrapper with explicitly overridden labels."""

    def __init__(self, base, labels, indices):
        self.base = base
        self.labels = np.asarray(labels, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = int(self.indices[i])
        item = dict(self.base[idx])
        item["labels"] = int(self.labels[idx])
        return item


def specs_for(r, n_classes: int, is_vision: bool):
    """Return [(loss_name, beta, lambda, params_dict), ...] for the modality."""
    if not is_vision:
        if not hasattr(r, "_text_loss_specs"):
            raise RuntimeError(
                "Runner is missing _text_loss_specs(n_classes) required for NLP datasets"
            )
        out = []
        for loss, params in r._text_loss_specs(n_classes):
            p = dict(params or {})
            if loss == "SDIV":
                out.append((str(loss), float(p["beta"]), float(p["lambda"]), p))
            else:
                out.append((str(loss), None, None, p))
        if not out:
            raise RuntimeError("_text_loss_specs returned no loss specifications")
        return out

    if hasattr(r, "valid_sdiv_grid"):
        out = [(loss, None, None, {}) for loss in BASELINES]
        out += [
            ("SDIV", float(b), float(l), {"beta": float(b), "lambda": float(l)})
            for b, l, _, _ in r.valid_sdiv_grid()
        ]
        return out
    raise RuntimeError(
        "Runner is missing valid_sdiv_grid() required for vision datasets"
    )


def lookup_nlp_loss_params(r, n_classes: int, loss: str, beta, lam) -> dict:
    for lname, pms in r._text_loss_specs(n_classes):
        p = dict(pms or {})
        if lname == loss and (
            loss != "SDIV"
            or (kv(p.get("beta")) == kv(beta) and kv(p.get("lambda")) == kv(lam))
        ):
            if loss == "SDIV":
                p.update({"beta": float(beta), "lambda": float(lam)})
            return p
    raise RuntimeError(
        f"Missing NLP loss specification for loss={loss!r}, beta={beta}, lambda={lam}"
    )


def bootstrap_ci(correct, seed, reps=4000):
    """Percentile example bootstrap CI, conditional on a fixed fitted model."""
    c = np.asarray(correct, dtype=np.float64)
    if c.ndim != 1 or not len(c) or not np.isfinite(c).all():
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = np.empty(reps, dtype=np.float64)
    chunk = max(1, min(reps, 1_000_000 // len(c)))
    for start in range(0, reps, chunk):
        n = min(chunk, reps - start)
        vals[start : start + n] = c[rng.integers(0, len(c), size=(n, len(c)))].mean(1)
    return (
        float(c.mean()),
        float(np.quantile(vals, 0.025)),
        float(np.quantile(vals, 0.975)),
        float(np.std(vals, ddof=1)),
    )


def per_class_error(y_true, y_pred, classes):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    rows = []
    for c in range(classes):
        mask = y_true == c
        n = int(mask.sum())
        pred = y_pred[mask]
        rows.append(
            {
                "class_id": c,
                "n": n,
                "correct": int((pred == c).sum()),
                "accuracy": float((pred == c).mean()) if n else np.nan,
                "error_rate": float((pred != c).mean()) if n else np.nan,
                "predicted_class_counts": (
                    json.dumps(np.bincount(pred, minlength=classes).tolist())
                    if n
                    else "[]"
                ),
            }
        )
    return rows


def fgsm_predictions(r, model, x, y, epsilon, dataset_name):
    """Untargeted Linf FGSM using CCE, on the runner's [0,1] image domain."""
    model.eval()
    predictions = []
    eps = float(epsilon)
    for xb, yb in r._image_batches(x, y, r.CFG["batch_size"], desc=None):
        if eps > 0.0:
            xb = xb.detach().clone().requires_grad_(True)
            with r.torch.enable_grad():
                logits = model(xb)
                loss = r.torch.nn.functional.cross_entropy(logits, yb)
                grad = r.torch.autograd.grad(loss, xb)[0]
            adv = (xb.detach() + eps * grad.sign()).clamp(0.0, 1.0)
            del logits, loss, grad
        else:
            adv = xb
        with r.torch.inference_mode():
            predictions.extend(model(adv).argmax(1).cpu().tolist())
    return np.asarray(y, dtype=np.int64), np.asarray(predictions, dtype=np.int64)


def clear_memory(r) -> None:
    r.gc.collect()
    if r.torch.cuda.is_available():
        r.torch.cuda.empty_cache()


def load_resumed_rows(
    paths: list[Path], signature: str, filter_rate=None, dedup_keys=None
) -> list[dict]:
    frames = []
    for p in paths:
        if not p.is_file():
            continue
        df = canonicalize_keys(pd.read_csv(p))
        if df.empty:
            continue
        if "run_signature" not in df or set(df.run_signature.astype(str)) != {signature}:
            raise RuntimeError(f"Incompatible resumable metrics: {p}")
        if filter_rate is not None:
            df = df[df["noise_rate"].map(kv) == kv(filter_rate)]
        if not df.empty:
            frames.append(df)
    if not frames:
        return []
    combined = pd.concat(frames, ignore_index=True)
    if dedup_keys:
        use_keys = [k for k in dedup_keys if k in combined.columns]
        if use_keys:
            combined = combined.drop_duplicates(use_keys, keep="last")
    return combined.to_dict("records")


def worker(args) -> None:
    r = load_runner(args.runner)
    r.CFG["dropout"] = args.dropout
    r.CFG["progress"] = True
    ds_name, fold = args.worker_dataset, args.worker_fold
    target_rate = args.worker_noise_rate
    sharded = target_rate is not None
    run_rates = [float(target_rate)] if sharded else list(args.noise_rates)

    split_dir = args.splits / ds_name
    split_manifest = json.loads((split_dir / "split_manifest.json").read_text())
    fold_data = np.load(split_dir / "fold_indices.npz")
    if sha256(split_dir / "fold_indices.npz") != split_manifest.get("fold_indices_sha256"):
        raise RuntimeError(f"{ds_name}: fold indices do not match their split manifest")
    train_idx = fold_data[f"fold_{fold}_train"]
    val_idx = fold_data[f"fold_{fold}_validation"]

    out = args.out / "folds" / ds_name / f"fold{fold}"
    out.mkdir(parents=True, exist_ok=True)
    signature = args.signature

    if sharded:
        shard_dir = out / "shards"
        shard_dir.mkdir(parents=True, exist_ok=True)
        slug = shard_slug(target_rate)
        metrics = shard_dir / f"{slug}_metrics.csv"
        attack_metrics = shard_dir / f"{slug}_fgsm.csv"
        resume_metric_paths = [out / "fold_metrics.csv", metrics]
        resume_attack_paths = [out / "fgsm_validation_metrics.csv", attack_metrics]
    else:
        metrics = out / "fold_metrics.csv"
        attack_metrics = out / "fgsm_validation_metrics.csv"
        resume_metric_paths = [metrics]
        resume_attack_paths = [attack_metrics]

    rows = (
        load_resumed_rows(
            resume_metric_paths,
            signature,
            filter_rate=target_rate if sharded else None,
            dedup_keys=["noise_rate", "loss", "beta", "lambda"],
        )
        if args.resume
        else []
    )
    if sharded and rows and not metrics.exists():
        atomic_csv(pd.DataFrame(rows), metrics)

    done = {
        (kv(z.get("noise_rate")), str(z["loss"]), kv(z.get("beta")), kv(z.get("lambda")))
        for z in rows
    }

    if ds_name in VISION:
        x, y, _, _, classes = r.load_data(ds_name)
        y = np.asarray(y, dtype=np.int64)
        if (
            len(y) != split_manifest["development_examples"]
            or stable_hash(y) != split_manifest["development_labels_sha256"]
        ):
            raise RuntimeError(
                f"{ds_name}: cached development labels do not match the split manifest"
            )
        specs = specs_for(r, classes, is_vision=True)
        attack_rows = (
            load_resumed_rows(
                resume_attack_paths,
                signature,
                filter_rate=target_rate if sharded else None,
                dedup_keys=["noise_rate", "loss", "beta", "lambda", "epsilon"],
            )
            if args.resume
            else []
        )
        if sharded and attack_rows and not attack_metrics.exists():
            atomic_csv(pd.DataFrame(attack_rows), attack_metrics)
        attack_done = {
            (
                kv(z.get("noise_rate")),
                str(z["loss"]),
                kv(z.get("beta")),
                kv(z.get("lambda")),
                kv(z.get("epsilon")),
            )
            for z in attack_rows
        }
        for rate in run_rates:
            noisy, flipped = noise_labels(
                y[train_idx],
                rate,
                classes,
                args.seed + fold * 1009 + rate_seed_offset(rate),
                r,
            )
            for loss, beta, lam, _params in specs:
                key = (kv(rate), loss, kv(beta), kv(lam))
                missing_attack = any(
                    (kv(rate), loss, kv(beta), kv(lam), kv(eps)) not in attack_done
                    for eps in args.fgsm_eps
                )
                if key in done and not missing_attack:
                    continue
                fit = r.fit_once(
                    x[train_idx],
                    noisy,
                    x[val_idx],
                    y[val_idx],
                    classes,
                    args.seed + fold * 1009,
                    loss,
                    beta,
                    lam,
                    dataset_name=ds_name,
                )
                model = r.VisionTransformer(3, classes, dataset_name=ds_name).to(
                    r.DEVICE
                )
                model.load_state_dict(fit["state"])
                model.eval()
                for eps in args.fgsm_eps:
                    akey = (kv(rate), loss, kv(beta), kv(lam), kv(eps))
                    if akey in attack_done:
                        continue
                    yt, yp = fgsm_predictions(r, model, x[val_idx], y[val_idx], eps, ds_name)
                    attack_rows.append(
                        {
                            "dataset": ds_name,
                            "fold": fold,
                            "noise_rate": rate,
                            "loss": loss,
                            "beta": beta,
                            "lambda": lam,
                            "epsilon": eps,
                            "val_accuracy": float(np.mean(yt == yp)),
                            "n_validation": len(yt),
                            "run_signature": signature,
                        }
                    )
                    atomic_csv(pd.DataFrame(attack_rows), attack_metrics)
                    attack_done.add(akey)
                del model
                if key not in done:
                    rows.append(
                        {
                            "dataset": ds_name,
                            "fold": fold,
                            "noise_rate": rate,
                            "loss": loss,
                            "beta": beta,
                            "lambda": lam,
                            "dropout": args.dropout,
                            "n_train": len(train_idx),
                            "n_validation": len(val_idx),
                            "n_flipped_train_labels": flipped,
                            "val_accuracy": fit["val_accuracy"],
                            "val_balanced_accuracy": fit["val_balanced_accuracy"],
                            "val_macro_f1": fit["val_macro_f1"],
                            "fit_seconds": fit["seconds"],
                            "run_signature": signature,
                        }
                    )
                    atomic_csv(pd.DataFrame(rows), metrics)
                    done.add(key)
                del fit
                clear_memory(r)
    else:
        from datasets import load_dataset
        from torch.utils.data import Subset
        from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding

        info = r.NLP_INFO[ds_name]
        raw = load_dataset(
            info["hf_name"],
            info["hf_config"],
            cache_dir=os.environ.get("HF_DATASETS_CACHE"),
            download_mode="reuse_dataset_if_exists",
        )
        splits, _ = r._make_nlp_splits(raw, ds_name, args.seed)
        texts = [*splits["train"][0], *splits["validation"][0]]
        y = np.asarray([*splits["train"][1], *splits["validation"][1]], dtype=np.int64)
        if (
            len(y) != split_manifest["development_examples"]
            or stable_hash(y) != split_manifest["development_labels_sha256"]
        ):
            raise RuntimeError(f"{ds_name}: cached NLP labels do not match split manifest")
        if ordered_text_hash(texts) != split_manifest.get("development_text_sha256"):
            raise RuntimeError(f"{ds_name}: NLP text/order does not match split manifest")
        classes = int(info["num_classes"])
        specs = specs_for(r, classes, is_vision=False)
        hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
        tokenizer = AutoTokenizer.from_pretrained(
            r._nlp_model_id(ds_name),
            use_fast=True,
            local_files_only=True,
            cache_dir=hub_cache,
        )
        collator = DataCollatorWithPadding(
            tokenizer=tokenizer,
            padding=True,
            pad_to_multiple_of=8 if r.DEVICE.type == "cuda" else None,
            return_tensors="pt",
        )
        base = r.TextRows(texts, y.tolist(), tokenizer, r.CFG["nlp_max_len"])
        template = AutoModel.from_pretrained(
            r._nlp_model_id(ds_name),
            local_files_only=True,
            attn_implementation="sdpa",
            cache_dir=hub_cache,
        ).cpu()
        template.config.use_cache = False
        pred_dir = out / "fold_predictions"
        pred_dir.mkdir(exist_ok=True)
        for rate in run_rates:
            noisy, flipped = noise_labels(
                y[train_idx],
                rate,
                classes,
                args.seed + fold * 1009 + rate_seed_offset(rate),
                r,
            )
            noisy_full = y.copy()
            noisy_full[train_idx] = noisy
            train_ds = LabelOverride(base, noisy_full, train_idx)
            val_ds = Subset(base, val_idx.tolist())
            val_loader = r._nlp_loader(val_ds, tokenizer, collator, False, args.seed + fold)
            for loss, beta, lam, params in specs:
                key = (kv(rate), loss, kv(beta), kv(lam))
                if key in done:
                    continue
                spec_params = dict(params)
                if loss == "SDIV":
                    spec_params.update({"beta": float(beta), "lambda": float(lam)})
                run_key = safe_slug(
                    f"{ds_name}_noise{rate}_fold{fold}_{loss}_{beta}_{lam}"
                )
                result, _ = r._train_nlp_once(
                    template,
                    train_ds,
                    val_loader,
                    None,
                    tokenizer,
                    collator,
                    (loss, spec_params),
                    classes,
                    args.seed + fold * 1009,
                    run_key,
                    pred_dir,
                    evaluate_test=False,
                )
                rows.append(
                    {
                        "dataset": ds_name,
                        "fold": fold,
                        "noise_rate": rate,
                        "loss": loss,
                        "beta": beta,
                        "lambda": lam,
                        "dropout": args.dropout,
                        "n_train": len(train_idx),
                        "n_validation": len(val_idx),
                        "n_flipped_train_labels": flipped,
                        "val_accuracy": result["val_accuracy"],
                        "val_balanced_accuracy": result["val_balanced_accuracy"],
                        "val_macro_f1": result["val_macro_f1"],
                        "val_nll": result["val_nll"],
                        "best_epoch": result["best_epoch"],
                        "fit_seconds": result["seconds"],
                        "run_signature": signature,
                    }
                )
                atomic_csv(pd.DataFrame(rows), metrics)
                done.add(key)
                clear_memory(r)
        del template, base, tokenizer, collator
        clear_memory(r)

    if sharded:
        atomic_json(
            out / "shards" / f"{shard_slug(target_rate)}_manifest.json",
            {
                "status": "complete",
                "signature": signature,
                "dataset": ds_name,
                "fold": fold,
                "noise_rate": float(target_rate),
            },
        )
        print(
            f"[SHARD COMPLETE] {ds_name} fold={fold} rate={target_rate} -> {metrics}",
            flush=True,
        )
    else:
        atomic_json(
            out / "run_manifest.json",
            {
                "status": "complete",
                "signature": signature,
                "dataset": ds_name,
                "fold": fold,
                "noise_rates": args.noise_rates,
                "protocol": "corrupt training labels only; clean validation labels",
            },
        )
        print(f"[FOLD COMPLETE] {ds_name} fold={fold} -> {metrics}", flush=True)


def merge_fold_shards(args, ds: str, fold: int) -> None:
    """Merge completed noise-rate shard CSVs into canonical fold CSV + manifest."""
    out = args.out / "folds" / ds / f"fold{fold}"
    shard_dir = out / "shards"
    metric_paths = [out / "fold_metrics.csv"] + [
        shard_dir / f"{shard_slug(rate)}_metrics.csv" for rate in args.noise_rates
    ]
    rows = load_resumed_rows(
        metric_paths,
        args.signature,
        dedup_keys=["noise_rate", "loss", "beta", "lambda"],
    )
    if not rows:
        raise RuntimeError(f"{ds} fold={fold}: no shard rows found to merge")
    frame = pd.DataFrame(rows)
    present_rates = set(frame["noise_rate"].map(kv))
    expected_rates = {kv(r) for r in args.noise_rates}
    if not expected_rates.issubset(present_rates):
        raise RuntimeError(
            f"{ds} fold={fold}: missing rates during merge: {expected_rates - present_rates}"
        )
    atomic_csv(frame, out / "fold_metrics.csv")

    if ds in VISION:
        attack_paths = [out / "fgsm_validation_metrics.csv"] + [
            shard_dir / f"{shard_slug(rate)}_fgsm.csv" for rate in args.noise_rates
        ]
        arows = load_resumed_rows(
            attack_paths,
            args.signature,
            dedup_keys=["noise_rate", "loss", "beta", "lambda", "epsilon"],
        )
        if not arows:
            raise RuntimeError(f"{ds} fold={fold}: no FGSM shard rows found to merge")
        atomic_csv(pd.DataFrame(arows), out / "fgsm_validation_metrics.csv")

    atomic_json(
        out / "run_manifest.json",
        {
            "status": "complete",
            "signature": args.signature,
            "dataset": ds,
            "fold": fold,
            "noise_rates": args.noise_rates,
            "protocol": "corrupt training labels only; clean validation labels",
        },
    )
    print(f"[FOLD MERGED] {ds} fold={fold} -> {out / 'fold_metrics.csv'}", flush=True)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    frame = canonicalize_keys(frame)
    grouped = frame.groupby(
        ["dataset", "noise_rate", "loss", "beta", "lambda"], dropna=False
    )
    out = grouped.agg(
        folds=("fold", "nunique"),
        validation_accuracy=("val_accuracy", "mean"),
        validation_sd=("val_accuracy", "std"),
        validation_macro_f1=("val_macro_f1", "mean"),
    ).reset_index()
    out["validation_fold_se"] = out.validation_sd / np.sqrt(out.folds)
    return out


def select_configs(summary: pd.DataFrame) -> pd.DataFrame:
    summary = canonicalize_keys(summary)
    selected = []
    for (ds, rate), part in summary.groupby(["dataset", "noise_rate"], dropna=False):
        for loss in sorted(set(part.loss) - {"SDIV"}):
            q = part[part.loss.eq(loss)]
            if len(q) != 1:
                raise RuntimeError(
                    f"{ds}/{rate}/{loss}: expected one baseline row, found {len(q)}"
                )
            selected.append(q.iloc[0].to_dict())
        q = part[part.loss.eq("SDIV")].sort_values(
            ["validation_accuracy", "validation_macro_f1", "beta", "lambda"],
            ascending=[False, False, True, True],
            na_position="last",
        )
        if q.empty:
            raise RuntimeError(f"{ds}/{rate}: missing SDIV configurations")
        selected.append(q.iloc[0].to_dict())
    return pd.DataFrame(selected)


def summarize_attacks(frame: pd.DataFrame) -> pd.DataFrame:
    frame = canonicalize_keys(frame)
    g = frame.groupby(
        ["dataset", "noise_rate", "epsilon", "loss", "beta", "lambda"], dropna=False
    )
    out = g.agg(
        folds=("fold", "nunique"),
        validation_accuracy=("val_accuracy", "mean"),
        validation_sd=("val_accuracy", "std"),
    ).reset_index()
    out["validation_fold_se"] = out.validation_sd / np.sqrt(out.folds)
    return out


def select_attack_configs(summary: pd.DataFrame) -> pd.DataFrame:
    summary = canonicalize_keys(summary)
    selected = []
    for (ds, rate, eps), part in summary.groupby(
        ["dataset", "noise_rate", "epsilon"], dropna=False
    ):
        for loss in sorted(set(part.loss) - {"SDIV"}):
            q = part[part.loss.eq(loss)]
            if len(q) != 1:
                raise RuntimeError(
                    f"{ds}/{rate}/{eps}/{loss}: expected one baseline row, found {len(q)}"
                )
            selected.append(q.iloc[0].to_dict())
        q = part[part.loss.eq("SDIV")].sort_values(
            ["validation_accuracy", "beta", "lambda"],
            ascending=[False, True, True],
            na_position="last",
        )
        if q.empty:
            raise RuntimeError(f"{ds}/{rate}/{eps}: missing SDIV grid")
        selected.append(q.iloc[0].to_dict())
    return pd.DataFrame(selected)


def aggregate_dataset(args, ds: str):
    """Aggregate 5 completed folds for a single dataset and generate its CV plots."""
    parts = []
    for fold in range(5):
        p = args.out / "folds" / ds / f"fold{fold}" / "fold_metrics.csv"
        if not p.is_file():
            raise FileNotFoundError(f"Missing completed fold output: {p}")
        f = canonicalize_keys(pd.read_csv(p))
        if set(f.run_signature.astype(str)) != {args.signature}:
            raise RuntimeError(f"Signature mismatch: {p}")
        parts.append(f)
    frame = pd.concat(parts, ignore_index=True)
    keys = ["fold", "noise_rate", "loss", "beta", "lambda"]
    if frame.duplicated(keys, keep=False).any():
        raise RuntimeError(f"{ds}: duplicate fold/configuration rows")
    if set(frame.fold.astype(int)) != set(range(5)):
        raise RuntimeError(f"{ds}: missing CV folds")
    per_configuration = frame.groupby(
        ["noise_rate", "loss", "beta", "lambda"], dropna=False
    ).fold.nunique()
    if not (per_configuration == 5).all():
        bad = per_configuration[per_configuration != 5].to_dict()
        raise RuntimeError(
            f"{ds}: one or more noise/loss configurations are missing CV folds: {bad}"
        )
    summary = summarize(frame)
    selected = select_configs(summary)
    d = args.out / ds
    d.mkdir(parents=True, exist_ok=True)
    atomic_csv(frame, d / "cv5_fold_metrics.csv")
    atomic_csv(summary, d / "cv5_validation_summary.csv")
    atomic_csv(selected, d / "cv5_selected_configurations.csv")
    plots(summary, selected, args.out)

    attack_summary, attack_selected = pd.DataFrame(), pd.DataFrame()
    if ds in VISION:
        af_parts = []
        for fold in range(5):
            ap = args.out / "folds" / ds / f"fold{fold}" / "fgsm_validation_metrics.csv"
            if not ap.is_file():
                raise FileNotFoundError(f"Missing completed fold FGSM results: {ap}")
            z = canonicalize_keys(pd.read_csv(ap))
            if set(z.run_signature.astype(str)) != {args.signature}:
                raise RuntimeError(f"Signature mismatch: {ap}")
            af_parts.append(z)
        af = pd.concat(af_parts, ignore_index=True)
        akeys = ["fold", "noise_rate", "epsilon", "loss", "beta", "lambda"]
        if af.duplicated(akeys, keep=False).any():
            raise RuntimeError(f"{ds}: duplicate FGSM validation rows")
        attack_summary = summarize_attacks(af)
        if not (attack_summary.folds == 5).all():
            raise RuntimeError(f"{ds}: incomplete 5-fold FGSM validation grid")
        attack_selected = select_attack_configs(attack_summary)
        atomic_csv(af, d / "cv5_fold_fgsm_validation_metrics.csv")
        atomic_csv(attack_summary, d / "cv5_fgsm_validation_summary.csv")
        atomic_csv(attack_selected, d / "cv5_fgsm_selected_configurations.csv")
        attack_grid_plots(attack_summary, args.out)

    print(f"[CV AGGREGATED + PLOTTED] {ds} -> {d}", flush=True)
    return summary, selected, attack_summary, attack_selected


def final_test(
    args, r, ds: str, selected: pd.DataFrame, attack_selected: pd.DataFrame, signature: str
):
    """Refit on full official development pool; test only after CV selection."""
    from sklearn.metrics import balanced_accuracy_score, f1_score

    r.CFG["dropout"] = args.dropout
    r.CFG["progress"] = True

    directory = args.out / "final" / ds
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "final_test_metrics.csv"
    errpath = directory / "class_error_analysis.csv"

    if args.resume and path.is_file():
        prior = pd.read_csv(path)
        if not prior.empty and set(prior.run_signature.astype(str)) != {signature}:
            raise RuntimeError(f"Incompatible final metrics: {path}")
        done = {(kv(z.noise_rate), str(z.loss)) for z in prior.itertuples()}
        rows = prior.to_dict("records")
    else:
        done, rows = set(), []

    if ds in VISION:
        x, y, x_test, y_test, classes = r.load_data(ds)
        y = np.asarray(y, dtype=np.int64)
        y_test = np.asarray(y_test, dtype=np.int64)
        manifest = json.loads((args.splits / ds / "split_manifest.json").read_text())
        if (
            len(y) != manifest.get("development_examples")
            or stable_hash(y) != manifest.get("development_labels_sha256")
        ):
            raise RuntimeError(
                f"{ds}: development labels do not match the split manifest"
            )
        if (
            len(y_test) != manifest.get("held_out_test_examples")
            or stable_hash(y_test) != manifest.get("held_out_test_labels_sha256")
        ):
            raise RuntimeError(
                f"{ds}: official test labels do not match the split manifest"
            )

        afile = directory / "final_test_fgsm_metrics.csv"
        old_attack = (
            pd.read_csv(afile) if args.resume and afile.exists() else pd.DataFrame()
        )
        if not old_attack.empty and set(old_attack.run_signature.astype(str)) != {
            signature
        }:
            raise RuntimeError(f"Incompatible FGSM metrics: {afile}")
        attack_done = {
            (kv(z.noise_rate), str(z.loss), kv(z.epsilon))
            for z in old_attack.itertuples()
        }

        plan: dict[tuple, dict] = {}
        for i, choice in selected[selected.dataset.eq(ds)].iterrows():
            rate, loss = float(choice.noise_rate), str(choice.loss)
            if (kv(rate), loss) in done:
                continue
            beta = None if pd.isna(choice.beta) else float(choice.beta)
            lam = None if pd.isna(choice["lambda"]) else float(choice["lambda"])
            cfg_key = (kv(rate), loss, kv(beta), kv(lam))
            entry = plan.setdefault(
                cfg_key,
                {
                    "rate": rate,
                    "loss": loss,
                    "beta": beta,
                    "lam": lam,
                    "clean_idx": None,
                    "attacks": [],
                },
            )
            entry["clean_idx"] = int(i)

        if not attack_selected.empty:
            for j, choice in attack_selected[attack_selected.dataset.eq(ds)].iterrows():
                rate = float(choice.noise_rate)
                loss = str(choice.loss)
                eps = float(choice.epsilon)
                if (kv(rate), loss, kv(eps)) in attack_done:
                    continue
                beta = None if pd.isna(choice.beta) else float(choice.beta)
                lam = None if pd.isna(choice["lambda"]) else float(choice["lambda"])
                cfg_key = (kv(rate), loss, kv(beta), kv(lam))
                entry = plan.setdefault(
                    cfg_key,
                    {
                        "rate": rate,
                        "loss": loss,
                        "beta": beta,
                        "lam": lam,
                        "clean_idx": None,
                        "attacks": [],
                    },
                )
                entry["attacks"].append((int(j), eps))

        for entry in plan.values():
            rate = entry["rate"]
            loss = entry["loss"]
            beta = entry["beta"]
            lam = entry["lam"]
            noisy, flipped = noise_labels(
                y,
                rate,
                classes,
                args.seed + 880001 + rate_seed_offset(rate),
                r,
            )
            fit = r.fit_once(
                x,
                noisy,
                None,
                None,
                classes,
                args.seed + 880001,
                loss,
                beta,
                lam,
                dataset_name=ds,
                evaluate_validation=False,
            )
            model = r.VisionTransformer(3, classes, dataset_name=ds).to(r.DEVICE)
            model.load_state_dict(fit["state"])
            model.eval()
            del fit

            if entry["clean_idx"] is not None:
                i = entry["clean_idx"]
                clean_pred = []
                for xb, _yb in r._image_batches(
                    x_test, y_test, r.CFG["batch_size"], desc=None
                ):
                    with r.torch.inference_mode():
                        clean_pred.extend(model(xb).argmax(1).cpu().tolist())
                clean_pred = np.asarray(clean_pred, dtype=np.int64)
                clean_acc, clean_lo, clean_hi, clean_se = bootstrap_ci(
                    (clean_pred == y_test).astype(np.uint8), args.seed + i
                )
                record = {
                    "dataset": ds,
                    "noise_rate": rate,
                    "loss": loss,
                    "beta": beta,
                    "lambda": lam,
                    "n_flipped_train_labels": flipped,
                    "test_accuracy": clean_acc,
                    "test_bootstrap_95ci_lower": clean_lo,
                    "test_bootstrap_95ci_upper": clean_hi,
                    "test_example_bootstrap_se": clean_se,
                    "bootstrap_interval": "95% example-level percentile CI; conditional on fitted model",
                    "test_balanced_accuracy": float(
                        balanced_accuracy_score(y_test, clean_pred)
                    ),
                    "test_macro_f1": float(
                        f1_score(
                            y_test,
                            clean_pred,
                            labels=np.arange(classes),
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "test_n": len(y_test),
                    "test_predictions_sha256": stable_hash(clean_pred),
                    "run_signature": signature,
                }
                np.savez_compressed(
                    directory / f"{safe_slug(loss)}_noise{rate}_predictions.npz",
                    y_true=y_test,
                    y_pred=clean_pred,
                )
                rows.append(record)
                atomic_csv(pd.DataFrame(rows), path)
                done.add((kv(rate), loss))

                err = pd.DataFrame(
                    [
                        {
                            "dataset": ds,
                            "noise_rate": rate,
                            "loss": loss,
                            "attack": "none",
                            "epsilon": np.nan,
                            **e,
                        }
                        for e in per_class_error(y_test, clean_pred, classes)
                    ]
                )
                olderr = pd.read_csv(errpath) if errpath.exists() else pd.DataFrame()
                atomic_csv(upsert_rows(olderr, err, ERROR_UPSERT_KEYS), errpath)

            for j, eps in entry["attacks"]:
                yt, yp = fgsm_predictions(r, model, x_test, y_test, eps, ds)
                acc, lo, hi, se = bootstrap_ci(
                    (yt == yp).astype(np.uint8),
                    args.seed + j + int(round(eps * 255)) * 31,
                )
                row = {
                    "dataset": ds,
                    "noise_rate": rate,
                    "loss": loss,
                    "beta": beta,
                    "lambda": lam,
                    "attack": "FGSM",
                    "epsilon": eps,
                    "n_flipped_train_labels": flipped,
                    "test_accuracy": acc,
                    "test_bootstrap_95ci_lower": lo,
                    "test_bootstrap_95ci_upper": hi,
                    "test_example_bootstrap_se": se,
                    "bootstrap_interval": "95% example-level percentile CI; conditional on fitted model",
                    "test_balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
                    "test_macro_f1": float(
                        f1_score(
                            yt,
                            yp,
                            labels=np.arange(classes),
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "test_n": len(yt),
                    "test_predictions_sha256": stable_hash(yp),
                    "run_signature": signature,
                }
                old_attack = pd.concat(
                    [old_attack, pd.DataFrame([row])], ignore_index=True
                )
                atomic_csv(old_attack, afile)
                err = pd.DataFrame(
                    [
                        {
                            "dataset": ds,
                            "noise_rate": rate,
                            "loss": loss,
                            "attack": "FGSM",
                            "epsilon": eps,
                            **e,
                        }
                        for e in per_class_error(yt, yp, classes)
                    ]
                )
                olde = pd.read_csv(errpath) if errpath.exists() else pd.DataFrame()
                atomic_csv(upsert_rows(olde, err, ERROR_UPSERT_KEYS), errpath)
                attack_done.add((kv(rate), loss, kv(eps)))

            del model
            clear_memory(r)
    else:
        from datasets import load_dataset
        from transformers import AutoModel, AutoTokenizer, DataCollatorWithPadding

        info = r.NLP_INFO[ds]
        raw = load_dataset(
            info["hf_name"],
            info["hf_config"],
            cache_dir=os.environ.get("HF_DATASETS_CACHE"),
            download_mode="reuse_dataset_if_exists",
        )
        splits, _ = r._make_nlp_splits(raw, ds, args.seed)
        texts = [*splits["train"][0], *splits["validation"][0]]
        y = np.asarray([*splits["train"][1], *splits["validation"][1]], dtype=np.int64)
        test_texts, test_y = splits["test"]
        test_y = np.asarray(test_y, dtype=np.int64)
        manifest = json.loads((args.splits / ds / "split_manifest.json").read_text())
        if (
            len(y) != manifest["development_examples"]
            or stable_hash(y) != manifest["development_labels_sha256"]
        ):
            raise RuntimeError(
                f"{ds}: final NLP development labels do not match CV split manifest"
            )
        if (
            len(test_y) != manifest["held_out_test_examples"]
            or stable_hash(test_y) != manifest["held_out_test_labels_sha256"]
        ):
            raise RuntimeError(
                f"{ds}: final NLP test labels do not match CV split manifest"
            )
        if (
            ordered_text_hash(texts) != manifest.get("development_text_sha256")
            or ordered_text_hash(test_texts) != manifest.get("test_text_sha256")
        ):
            raise RuntimeError(
                f"{ds}: final NLP text/order does not match CV split manifest"
            )
        hub_cache = os.environ.get("HUGGINGFACE_HUB_CACHE")
        tok = AutoTokenizer.from_pretrained(
            r._nlp_model_id(ds),
            use_fast=True,
            local_files_only=True,
            cache_dir=hub_cache,
        )
        coll = DataCollatorWithPadding(
            tokenizer=tok,
            padding=True,
            pad_to_multiple_of=8 if r.DEVICE.type == "cuda" else None,
            return_tensors="pt",
        )
        base = r.TextRows(texts, y.tolist(), tok, r.CFG["nlp_max_len"])
        test_ds = r.TextRows(test_texts, test_y.tolist(), tok, r.CFG["nlp_max_len"])
        test_loader = r._nlp_loader(test_ds, tok, coll, False, args.seed)
        template = AutoModel.from_pretrained(
            r._nlp_model_id(ds),
            local_files_only=True,
            attn_implementation="sdpa",
            cache_dir=hub_cache,
        ).cpu()
        template.config.use_cache = False
        pred_dir = directory / "predictions"
        pred_dir.mkdir(exist_ok=True)

        classes = int(info["num_classes"])
        for i, choice in selected[selected.dataset.eq(ds)].iterrows():
            rate, loss = float(choice.noise_rate), str(choice.loss)
            if (kv(rate), loss) in done:
                continue
            beta = None if pd.isna(choice.beta) else float(choice.beta)
            lam = None if pd.isna(choice["lambda"]) else float(choice["lambda"])
            noisy, flipped = noise_labels(
                y, rate, classes, args.seed + 880001 + rate_seed_offset(rate), r
            )
            train_ds = LabelOverride(base, noisy, np.arange(len(y)))
            params = lookup_nlp_loss_params(r, classes, loss, beta, lam)
            run_key = safe_slug(f"final_{ds}_noise{rate}_{loss}_{beta}_{lam}")
            r._train_nlp_once(
                template,
                train_ds,
                None,
                test_loader,
                tok,
                coll,
                (loss, params),
                classes,
                args.seed + 880001,
                run_key,
                pred_dir,
                evaluate_test=True,
                fixed_epochs=int(r.CFG["nlp_epochs"]),
                save_checkpoint=True,
            )
            pred = np.load(pred_dir / f"{run_key}.npz")
            yt, yp = pred["y_true"], pred["y_pred"]
            acc, lo, hi, se = bootstrap_ci((yt == yp).astype(np.uint8), args.seed + i)
            row = {
                "dataset": ds,
                "noise_rate": rate,
                "loss": loss,
                "beta": beta,
                "lambda": lam,
                "n_flipped_train_labels": flipped,
                "test_accuracy": acc,
                "test_bootstrap_95ci_lower": lo,
                "test_bootstrap_95ci_upper": hi,
                "test_example_bootstrap_se": se,
                "bootstrap_interval": "95% example-level percentile CI; conditional on fitted model",
                "test_balanced_accuracy": float(balanced_accuracy_score(yt, yp)),
                "test_macro_f1": float(
                    f1_score(
                        yt,
                        yp,
                        labels=np.arange(classes),
                        average="macro",
                        zero_division=0,
                    )
                ),
                "test_n": len(yt),
                "test_predictions_sha256": stable_hash(yp),
                "run_signature": signature,
            }
            rows.append(row)
            atomic_csv(pd.DataFrame(rows), path)
            done.add((kv(rate), loss))
            err = pd.DataFrame(
                [
                    {
                        "dataset": ds,
                        "noise_rate": rate,
                        "loss": loss,
                        "attack": "none",
                        "epsilon": np.nan,
                        **e,
                    }
                    for e in per_class_error(yt, yp, classes)
                ]
            )
            olde = pd.read_csv(errpath) if errpath.exists() else pd.DataFrame()
            atomic_csv(upsert_rows(olde, err, ERROR_UPSERT_KEYS), errpath)
            clear_memory(r)

        del template, base, test_ds, tok, coll
        clear_memory(r)
        print(
            f"[INFO] {ds}: uniform-noise final test completed; pixel-space FGSM is not applicable to tokenized text.",
            flush=True,
        )

    build_dataset_error_analysis(args.out, ds)
    final_plots(args.out, [ds])
    atomic_json(
        directory / "final_manifest.json",
        {"status": "complete", "signature": signature, "dataset": ds},
    )
    print(f"[FINAL COMPLETE + PLOTTED + ERROR ANALYZED] {ds} -> {directory}", flush=True)
    return pd.DataFrame(rows)


def _confusion_from_class_rows(group: pd.DataFrame) -> tuple[np.ndarray, list[int]]:
    g = group.sort_values("class_id")
    class_ids = g["class_id"].astype(int).tolist()
    n_cls = max(class_ids) + 1 if class_ids else 0
    cm = np.zeros((n_cls, n_cls), dtype=np.int64)
    for row in g.itertuples():
        c = int(row.class_id)
        try:
            counts = json.loads(row.predicted_class_counts)
        except Exception:
            counts = []
        if len(counts) == n_cls:
            cm[c, :] = counts
    return cm, class_ids


def build_dataset_error_analysis(out: Path, ds: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-method error summary, top confusion pairs, and SDIV gains."""
    directory = out / "final" / ds
    errpath = directory / "class_error_analysis.csv"
    if not errpath.is_file():
        return pd.DataFrame(), pd.DataFrame()
    df = canonicalize_keys(pd.read_csv(errpath))
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()
    if "attack" not in df.columns:
        df["attack"] = "none"
    df["attack"] = df["attack"].fillna("none")
    if "epsilon" not in df.columns:
        df["epsilon"] = np.nan

    summary_rows = []
    for (rate, attack, eps, loss), g in df.groupby(
        ["noise_rate", "attack", "epsilon", "loss"], dropna=False
    ):
        total_n = int(g["n"].sum())
        total_correct = int(g["correct"].sum())
        total_errors = total_n - total_correct
        overall_err = (total_errors / total_n) if total_n else np.nan
        macro_err = float(g["error_rate"].mean())
        valid = g.dropna(subset=["error_rate"])
        if not valid.empty:
            worst = valid.loc[valid["error_rate"].idxmax()]
            best = valid.loc[valid["error_rate"].idxmin()]
            worst_id, worst_err = int(worst["class_id"]), float(worst["error_rate"])
            best_id, best_err = int(best["class_id"]), float(best["error_rate"])
        else:
            worst_id, worst_err, best_id, best_err = -1, np.nan, -1, np.nan

        cm, _ = _confusion_from_class_rows(g)
        top_pair, top_cnt, top_share = "none", 0, 0.0
        if cm.size > 0 and total_errors > 0:
            off = cm.copy()
            np.fill_diagonal(off, 0)
            flat_idx = int(np.argmax(off))
            ti, pj = divmod(flat_idx, off.shape[1])
            top_cnt = int(off[ti, pj])
            if top_cnt > 0:
                top_pair = f"{ti}->{pj}"
                top_share = float(top_cnt / total_errors)

        summary_rows.append(
            {
                "dataset": ds,
                "noise_rate": float(rate),
                "attack": str(attack),
                "epsilon": np.nan if pd.isna(eps) else float(eps),
                "loss": str(loss),
                "total_n": total_n,
                "total_errors": total_errors,
                "overall_accuracy": (1.0 - overall_err) if pd.notna(overall_err) else np.nan,
                "overall_error_rate": overall_err,
                "macro_class_error_rate": macro_err,
                "worst_class_id": worst_id,
                "worst_class_error_rate": worst_err,
                "best_class_id": best_id,
                "best_class_error_rate": best_err,
                "top_confusion_pair": top_pair,
                "top_confusion_count": top_cnt,
                "top_confusion_share_of_errors": top_share,
            }
        )

    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty:
        atomic_csv(summary_df, directory / "error_analysis_summary.csv")

    comp_rows = []
    for (rate, attack, eps), part in summary_df.groupby(
        ["noise_rate", "attack", "epsilon"], dropna=False
    ):
        sdiv_q = part[part["loss"].eq("SDIV")]
        if sdiv_q.empty:
            continue
        sdiv = sdiv_q.iloc[0]
        cce_q = part[part["loss"].eq("CCE")]
        bases = part[~part["loss"].eq("SDIV")]
        cce_acc = float(cce_q.iloc[0]["overall_accuracy"]) if not cce_q.empty else np.nan
        cce_err = float(cce_q.iloc[0]["overall_error_rate"]) if not cce_q.empty else np.nan
        if not bases.empty:
            best_base = bases.loc[bases["overall_accuracy"].idxmax()]
            best_base_name = str(best_base["loss"])
            best_base_acc = float(best_base["overall_accuracy"])
            best_base_err = float(best_base["overall_error_rate"])
        else:
            best_base_name, best_base_acc, best_base_err = "", np.nan, np.nan

        sdiv_acc = float(sdiv["overall_accuracy"])
        sdiv_err = float(sdiv["overall_error_rate"])
        rel_err_red_cce = (
            (cce_err - sdiv_err) / cce_err
            if pd.notna(cce_err) and cce_err > 0
            else np.nan
        )
        rel_err_red_best = (
            (best_base_err - sdiv_err) / best_base_err
            if pd.notna(best_base_err) and best_base_err > 0
            else np.nan
        )
        rank = int((part["overall_accuracy"] > sdiv_acc).sum()) + 1
        comp_rows.append(
            {
                "dataset": ds,
                "noise_rate": float(rate),
                "attack": str(attack),
                "epsilon": np.nan if pd.isna(eps) else float(eps),
                "sdiv_accuracy": sdiv_acc,
                "sdiv_error_rate": sdiv_err,
                "sdiv_rank": rank,
                "cce_accuracy": cce_acc,
                "sdiv_minus_cce_acc": sdiv_acc - cce_acc if pd.notna(cce_acc) else np.nan,
                "rel_error_reduction_vs_cce": rel_err_red_cce,
                "best_baseline": best_base_name,
                "best_baseline_accuracy": best_base_acc,
                "sdiv_minus_best_baseline_acc": (
                    sdiv_acc - best_base_acc if pd.notna(best_base_acc) else np.nan
                ),
                "rel_error_reduction_vs_best_baseline": rel_err_red_best,
                "sdiv_worst_class_error": float(sdiv["worst_class_error_rate"]),
                "sdiv_top_confusion": str(sdiv["top_confusion_pair"]),
            }
        )
    comp_df = pd.DataFrame(comp_rows)
    if not comp_df.empty:
        atomic_csv(comp_df, directory / "sdiv_vs_baselines_comparison.csv")
    return summary_df, comp_df


def plots(summary: pd.DataFrame, selected: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for ds in sorted(summary.dataset.unique()):
        q = summary[(summary.dataset == ds) & summary.loss.eq("SDIV")]
        if not q.empty:
            for rate, sub in q.groupby("noise_rate"):
                pivot = (
                    sub.pivot(index="beta", columns="lambda", values="validation_accuracy")
                    .sort_index()
                    .sort_index(axis=1)
                )
                fig, ax = plt.subplots(figsize=(8, 5))
                im = ax.imshow(
                    pivot.to_numpy(), vmin=0, vmax=1, cmap="viridis", aspect="auto"
                )
                ax.set_xticks(
                    range(len(pivot.columns)), [f"{x:g}" for x in pivot.columns]
                )
                ax.set_yticks(
                    range(len(pivot.index)), [f"{x:g}" for x in pivot.index]
                )
                ax.set_xlabel("lambda")
                ax.set_ylabel("beta")
                ax.set_title(f"{ds}: SDIV validation accuracy, noise={rate:.0%}")
                for i in range(len(pivot.index)):
                    for j in range(len(pivot.columns)):
                        v = pivot.iloc[i, j]
                        if pd.notna(v):
                            ax.text(
                                j,
                                i,
                                f"{v:.1%}",
                                ha="center",
                                va="center",
                                color="white" if v < 0.55 else "black",
                                fontsize=8,
                            )
                fig.colorbar(im, ax=ax, label="5-fold validation accuracy")
                fig.tight_layout()
                fig.savefig(out / f"{ds}_noise{rate:g}_sdiv_heatmap.png", dpi=220)
                plt.close(fig)

        part = selected[selected.dataset.eq(ds)]
        losses = sorted(part.loss.unique(), key=lambda x: (x != "SDIV", x))
        if not losses:
            continue
        ncols = min(3, len(losses))
        nrows = math.ceil(len(losses) / ncols)
        rates_ticks = sorted(part.noise_rate.dropna().unique().tolist())
        fig, axs = plt.subplots(
            nrows, ncols, figsize=(4.7 * ncols, 3.4 * nrows), sharex=True, sharey=True
        )
        axs_arr = np.atleast_2d(axs).reshape(nrows, ncols)
        for ax, loss in zip(axs_arr.flat, losses):
            z = part[part.loss.eq(loss)].sort_values("noise_rate")
            color = LOSS_COLORS.get(loss)
            yerr = np.nan_to_num(z.validation_fold_se.to_numpy(), nan=0.0)
            ax.errorbar(
                z.noise_rate,
                z.validation_accuracy,
                yerr=np.maximum(0.0, yerr),
                marker="o",
                capsize=3,
                color=color,
                lw=1.8,
            )
            for xval, yval, se in zip(
                z.noise_rate, z.validation_accuracy, z.validation_fold_se
            ):
                if pd.notna(yval):
                    label = f"{yval:.1%}\n±{se:.1%}" if pd.notna(se) else f"{yval:.1%}"
                    ax.annotate(
                        label,
                        (xval, yval),
                        xytext=(0, 7),
                        textcoords="offset points",
                        ha="center",
                        fontsize=7,
                    )
            ax.set_title(
                loss,
                color=color if loss == "SDIV" else "black",
                fontweight="bold" if loss == "SDIV" else "normal",
            )
            ax.set_xticks(rates_ticks, [f"{x:.0%}" for x in rates_ticks])
            ax.set_ylim(0, 1.14)
            ax.grid(alpha=0.2)
        for ax in axs_arr.flat[len(losses) :]:
            ax.axis("off")
        for ax in axs_arr[-1, :]:
            ax.set_xlabel("Training-label noise rate")
        for ax in axs_arr[:, 0]:
            ax.set_ylabel("Validation accuracy")
        fig.suptitle(
            f"{ds}: 5-fold uniform label-noise CV; mean ± between-fold SE\n"
            "SDIV is validation-selected separately at each noise rate",
            y=0.99,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(out / f"{ds}_uniform_noise_cv.png", dpi=220)
        plt.close(fig)


def _draw_vertical_bar_with_top_labels(
    labels: list[str],
    vals: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    ses: np.ndarray,
    title: str,
    save_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    x = np.arange(len(labels))
    yerr = np.vstack([np.maximum(0.0, vals - lo), np.maximum(0.0, hi - vals)])
    bar_colors = [LOSS_COLORS.get(lbl, "#4c78a8") for lbl in labels]
    fig, ax = plt.subplots(figsize=(max(9.5, 1.15 * len(labels)), 6.2))
    bars = ax.bar(
        x,
        vals,
        width=0.64,
        color=bar_colors,
        yerr=yerr,
        capsize=4,
        edgecolor="#222222",
        linewidth=0.6,
    )
    for b, v, u, se in zip(bars, vals, hi, ses):
        top_y = max(v, u) if np.isfinite(u) else v
        ax.annotate(
            f"{v:.1%}\n±{se:.1%}",
            (b.get_x() + b.get_width() / 2.0, top_y),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold" if b.get_facecolor()[:3] == (214 / 255, 39 / 255, 40 / 255) else "normal",
        )
    ax.set_xticks(x, labels, rotation=24, ha="right")
    ax.set_ylabel("Held-out test accuracy")
    ax.set_ylim(0, 1.18)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="y", alpha=0.22)
    fig.tight_layout()
    fig.savefig(save_path, dpi=220)
    plt.close(fig)


def final_plots(out: Path, names: list[str]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for ds in names:
        directory = out / "final" / ds
        cleanfile = directory / "final_test_metrics.csv"
        if cleanfile.exists():
            clean = canonicalize_keys(pd.read_csv(cleanfile))
            # 1. Vertical bar plots with value labels on top of every bar per noise rate
            for rate, z in clean.groupby("noise_rate"):
                z = z.sort_values("loss", key=lambda s: s.map(lambda v: (v != "SDIV", v)))
                _draw_vertical_bar_with_top_labels(
                    labels=z.loss.tolist(),
                    vals=z.test_accuracy.to_numpy(dtype=np.float64),
                    lo=z.test_bootstrap_95ci_lower.to_numpy(dtype=np.float64),
                    hi=z.test_bootstrap_95ci_upper.to_numpy(dtype=np.float64),
                    ses=z.test_example_bootstrap_se.to_numpy(dtype=np.float64),
                    title=(
                        f"{ds}: Final held-out test accuracy at {rate:.0%} uniform label noise\n"
                        "Error bars: 95% example-level bootstrap CI; labels: accuracy ± bootstrap SE"
                    ),
                    save_path=directory / f"{ds}_noise{rate:g}_final_test_bar.png",
                )

            # 2. Overlaid comparison line plot across noise rates (SDIV vs all baselines)
            losses = sorted(clean.loss.unique(), key=lambda x: (x != "SDIV", x))
            rates_ticks = sorted(clean.noise_rate.dropna().unique().tolist())
            if losses and len(rates_ticks) >= 1:
                fig, ax = plt.subplots(figsize=(9.5, 5.8))
                for loss in losses:
                    z = clean[clean.loss.eq(loss)].sort_values("noise_rate")
                    vals = z.test_accuracy.to_numpy(dtype=np.float64)
                    lo = z.test_bootstrap_95ci_lower.to_numpy(dtype=np.float64)
                    hi = z.test_bootstrap_95ci_upper.to_numpy(dtype=np.float64)
                    yerr = np.vstack([np.maximum(0.0, vals - lo), np.maximum(0.0, hi - vals)])
                    is_sdiv = loss == "SDIV"
                    ax.errorbar(
                        z.noise_rate,
                        vals,
                        yerr=yerr,
                        label=loss,
                        color=LOSS_COLORS.get(loss),
                        marker="o" if is_sdiv else "s",
                        markersize=6.5 if is_sdiv else 4.5,
                        lw=2.8 if is_sdiv else 1.5,
                        alpha=1.0 if is_sdiv else 0.85,
                        capsize=3,
                        zorder=10 if is_sdiv else 3,
                    )
                ax.set_xticks(rates_ticks, [f"{x:.0%}" for x in rates_ticks])
                ax.set_ylim(0, 1.08)
                ax.set_xlabel("Training-label uniform noise rate")
                ax.set_ylabel("Held-out test accuracy")
                ax.set_title(
                    f"{ds}: Held-out test accuracy vs. uniform label noise (SDIV vs. baselines)\n"
                    "95% example-level bootstrap CI; SDIV (β, λ) selected via 5-fold CV validation"
                )
                ax.grid(alpha=0.25)
                ax.legend(loc="best", ncol=2, fontsize=8.5, frameon=True)
                fig.tight_layout()
                fig.savefig(directory / f"{ds}_final_noise_line_comparison.png", dpi=220)
                plt.close(fig)

                # 3. Faceted 3x3 final held-out test noise line plot with value±SE annotations
                ncols = min(3, len(losses))
                nrows = math.ceil(len(losses) / ncols)
                fig, axs = plt.subplots(
                    nrows,
                    ncols,
                    figsize=(4.8 * ncols, 3.5 * nrows),
                    sharex=True,
                    sharey=True,
                )
                axs_arr = np.atleast_2d(axs).reshape(nrows, ncols)
                for ax, loss in zip(axs_arr.flat, losses):
                    z = clean[clean.loss.eq(loss)].sort_values("noise_rate")
                    vals = z.test_accuracy.to_numpy(dtype=np.float64)
                    lo = z.test_bootstrap_95ci_lower.to_numpy(dtype=np.float64)
                    hi = z.test_bootstrap_95ci_upper.to_numpy(dtype=np.float64)
                    yerr = np.vstack([np.maximum(0.0, vals - lo), np.maximum(0.0, hi - vals)])
                    ax.errorbar(
                        z.noise_rate,
                        vals,
                        yerr=yerr,
                        marker="o",
                        capsize=3,
                        lw=1.8,
                        color=LOSS_COLORS.get(loss),
                    )
                    for xx, v, se in zip(z.noise_rate, vals, z.test_example_bootstrap_se):
                        ax.annotate(
                            f"{v:.1%}\n±{se:.1%}",
                            (xx, v),
                            xytext=(0, 6),
                            textcoords="offset points",
                            ha="center",
                            fontsize=6.8,
                        )
                    ax.set_title(
                        loss,
                        color=LOSS_COLORS.get(loss) if loss == "SDIV" else "black",
                        fontweight="bold" if loss == "SDIV" else "normal",
                    )
                    ax.set_xticks(rates_ticks, [f"{x:.0%}" for x in rates_ticks])
                    ax.set_ylim(0, 1.15)
                    ax.grid(alpha=0.2)
                for ax in axs_arr.flat[len(losses) :]:
                    ax.axis("off")
                for ax in axs_arr[-1, :]:
                    ax.set_xlabel("Training-label noise rate")
                for ax in axs_arr[:, 0]:
                    ax.set_ylabel("Held-out test accuracy")
                fig.suptitle(
                    f"{ds}: Final held-out test accuracy across uniform label noise\n"
                    "95% example-level bootstrap CI; labels show accuracy ± bootstrap SE",
                    y=0.99,
                )
                fig.tight_layout(rect=(0, 0, 1, 0.95))
                fig.savefig(directory / f"{ds}_final_noise_line_faceted.png", dpi=220)
                plt.close(fig)

        # 4. FGSM plots: faceted line + overlaid comparison line + vertical bars per epsilon
        attackfile = directory / "final_test_fgsm_metrics.csv"
        if attackfile.exists():
            attacks = canonicalize_keys(pd.read_csv(attackfile))
            for rate, frame in attacks.groupby("noise_rate"):
                losses = sorted(frame.loss.unique(), key=lambda x: (x != "SDIV", x))
                if not losses:
                    continue
                eps_ticks = sorted((frame.epsilon * 255).round(6).unique().tolist())

                # 4a. Overlaid comparison line plot across FGSM epsilons
                fig, ax = plt.subplots(figsize=(9.5, 5.8))
                for loss in losses:
                    z = frame[frame.loss.eq(loss)].sort_values("epsilon")
                    vals = z.test_accuracy.to_numpy(dtype=np.float64)
                    lo = z.test_bootstrap_95ci_lower.to_numpy(dtype=np.float64)
                    hi = z.test_bootstrap_95ci_upper.to_numpy(dtype=np.float64)
                    yerr = np.vstack([np.maximum(0.0, vals - lo), np.maximum(0.0, hi - vals)])
                    is_sdiv = loss == "SDIV"
                    ax.errorbar(
                        z.epsilon * 255,
                        vals,
                        yerr=yerr,
                        label=loss,
                        color=LOSS_COLORS.get(loss),
                        marker="o" if is_sdiv else "s",
                        markersize=6.5 if is_sdiv else 4.5,
                        lw=2.8 if is_sdiv else 1.5,
                        alpha=1.0 if is_sdiv else 0.85,
                        capsize=3,
                        zorder=10 if is_sdiv else 3,
                    )
                ax.set_xticks(eps_ticks, [f"{t:g}" for t in eps_ticks])
                ax.set_ylim(0, 1.08)
                ax.set_xlabel("FGSM epsilon (pixels / 255)")
                ax.set_ylabel("Held-out test accuracy")
                ax.set_title(
                    f"{ds}: FGSM held-out test robustness (noise={rate:.0%}, SDIV vs. baselines)\n"
                    "95% example-level bootstrap CI; β, λ selected via 5-fold CV validation"
                )
                ax.grid(alpha=0.25)
                ax.legend(loc="best", ncol=2, fontsize=8.5, frameon=True)
                fig.tight_layout()
                fig.savefig(
                    directory / f"{ds}_noise{rate:g}_fgsm_line_comparison.png", dpi=220
                )
                plt.close(fig)

                # 4b. Faceted 3x3 FGSM line plot
                ncols = min(3, len(losses))
                nrows = math.ceil(len(losses) / ncols)
                fig, axs = plt.subplots(
                    nrows,
                    ncols,
                    figsize=(5.0 * ncols, 3.4 * nrows),
                    sharex=True,
                    sharey=True,
                )
                axs_arr = np.atleast_2d(axs).reshape(nrows, ncols)
                for ax, loss in zip(axs_arr.flat, losses):
                    z = frame[frame.loss.eq(loss)].sort_values("epsilon")
                    vals = z.test_accuracy.to_numpy(dtype=np.float64)
                    lo = z.test_bootstrap_95ci_lower.to_numpy(dtype=np.float64)
                    hi = z.test_bootstrap_95ci_upper.to_numpy(dtype=np.float64)
                    yerr = np.vstack([np.maximum(0.0, vals - lo), np.maximum(0.0, hi - vals)])
                    ax.errorbar(
                        z.epsilon * 255,
                        vals,
                        yerr=yerr,
                        marker="o",
                        capsize=3,
                        lw=1.7,
                        color=LOSS_COLORS.get(loss),
                    )
                    for xx, v, se in zip(
                        z.epsilon * 255, vals, z.test_example_bootstrap_se
                    ):
                        ax.annotate(
                            f"{v:.1%} ± {se:.1%}",
                            (xx, v),
                            xytext=(0, 6),
                            textcoords="offset points",
                            ha="center",
                            fontsize=6,
                        )
                    ax.set_title(
                        loss,
                        color=LOSS_COLORS.get(loss) if loss == "SDIV" else "black",
                        fontweight="bold" if loss == "SDIV" else "normal",
                    )
                    ax.set_xticks(eps_ticks, [f"{t:g}" for t in eps_ticks])
                    ax.set_ylim(0, 1.14)
                    ax.grid(alpha=0.2)
                for ax in axs_arr.flat[len(losses) :]:
                    ax.axis("off")
                for ax in axs_arr[-1, :]:
                    ax.set_xlabel("FGSM epsilon (pixels / 255)")
                for ax in axs_arr[:, 0]:
                    ax.set_ylabel("Held-out test accuracy")
                fig.suptitle(
                    f"{ds}: FGSM robustness after {rate:.0%} uniform training-label noise\n"
                    "95% example-level bootstrap CI; β, λ selected on fold validation separately for each epsilon",
                    y=0.99,
                )
                fig.tight_layout(rect=(0, 0, 1, 0.95))
                fig.savefig(directory / f"{ds}_noise{rate:g}_fgsm_test.png", dpi=220)
                plt.close(fig)

                # 4c. Vertical bar plot per FGSM epsilon (value labels on top of bars)
                bar_dir = directory / "fgsm_bar_plots"
                bar_dir.mkdir(exist_ok=True)
                for eps_val, sub in frame.groupby("epsilon"):
                    sub = sub.sort_values(
                        "loss", key=lambda s: s.map(lambda v: (v != "SDIV", v))
                    )
                    eps_px = float(eps_val) * 255.0
                    _draw_vertical_bar_with_top_labels(
                        labels=sub.loss.tolist(),
                        vals=sub.test_accuracy.to_numpy(dtype=np.float64),
                        lo=sub.test_bootstrap_95ci_lower.to_numpy(dtype=np.float64),
                        hi=sub.test_bootstrap_95ci_upper.to_numpy(dtype=np.float64),
                        ses=sub.test_example_bootstrap_se.to_numpy(dtype=np.float64),
                        title=(
                            f"{ds}: FGSM test accuracy (noise={rate:.0%}, ε={eps_px:g}/255)\n"
                            "Error bars: 95% bootstrap CI; labels: accuracy ± bootstrap SE"
                        ),
                        save_path=bar_dir
                        / f"{ds}_noise{rate:g}_eps{eps_px:g}_fgsm_bar.png",
                    )

        # 5. Error-analysis visuals: per-class error heatmaps & SDIV vs CCE confusion matrices
        errfile = directory / "class_error_analysis.csv"
        if errfile.exists():
            edf = canonicalize_keys(pd.read_csv(errfile))
            if not edf.empty:
                if "attack" not in edf.columns:
                    edf["attack"] = "none"
                edf["attack"] = edf["attack"].fillna("none")
                if "epsilon" not in edf.columns:
                    edf["epsilon"] = np.nan
                err_plot_dir = directory / "error_analysis_plots"
                err_plot_dir.mkdir(exist_ok=True)

                # Per-class error heatmap for clean/noise (attack == "none")
                noise_err = edf[edf["attack"].eq("none")]
                for rate, grp in noise_err.groupby("noise_rate"):
                    piv = grp.pivot_table(
                        index="loss", columns="class_id", values="error_rate"
                    )
                    order = sorted(piv.index.tolist(), key=lambda x: (x != "SDIV", x))
                    piv = piv.loc[order].sort_index(axis=1)
                    fig, ax = plt.subplots(
                        figsize=(max(7.5, 0.85 * len(piv.columns) + 2.5), 5.2)
                    )
                    im = ax.imshow(
                        piv.to_numpy(), vmin=0, vmax=1, cmap="magma_r", aspect="auto"
                    )
                    ax.set_xticks(range(len(piv.columns)), [str(c) for c in piv.columns])
                    ax.set_yticks(range(len(piv.index)), piv.index.tolist())
                    ax.set_xlabel("True class ID")
                    ax.set_ylabel("Loss function")
                    ax.set_title(
                        f"{ds}: Per-class held-out test error rate (noise={rate:.0%})"
                    )
                    for i in range(len(piv.index)):
                        for j in range(len(piv.columns)):
                            v = piv.iloc[i, j]
                            if pd.notna(v):
                                ax.text(
                                    j,
                                    i,
                                    f"{v:.1%}",
                                    ha="center",
                                    va="center",
                                    fontsize=7.5,
                                    color="white" if v > 0.45 else "black",
                                )
                    fig.colorbar(im, ax=ax, label="Class error rate")
                    fig.tight_layout()
                    fig.savefig(
                        err_plot_dir / f"{ds}_noise{rate:g}_class_error_heatmap.png",
                        dpi=220,
                    )
                    plt.close(fig)

                    # Side-by-side row-normalized confusion matrices: SDIV vs CCE
                    if {"SDIV", "CCE"}.issubset(set(grp["loss"])):
                        cm_sdiv, _ = _confusion_from_class_rows(
                            grp[grp["loss"].eq("SDIV")]
                        )
                        cm_cce, _ = _confusion_from_class_rows(
                            grp[grp["loss"].eq("CCE")]
                        )
                        if cm_sdiv.size > 0 and cm_cce.size > 0:
                            fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.4))
                            for ax, cm, title_loss in (
                                (axs[0], cm_sdiv, "SDIV"),
                                (axs[1], cm_cce, "CCE"),
                            ):
                                row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
                                norm = cm / row_sums
                                im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
                                n_c = cm.shape[0]
                                ax.set_xticks(range(n_c), [str(c) for c in range(n_c)])
                                ax.set_yticks(range(n_c), [str(c) for c in range(n_c)])
                                ax.set_xlabel("Predicted class")
                                ax.set_ylabel("True class")
                                ax.set_title(f"{title_loss} (noise={rate:.0%})")
                                for i in range(n_c):
                                    for j in range(n_c):
                                        val = norm[i, j]
                                        if val >= 0.01 or i == j:
                                            ax.text(
                                                j,
                                                i,
                                                f"{val:.0%}",
                                                ha="center",
                                                va="center",
                                                fontsize=7,
                                                color="white" if val > 0.55 else "black",
                                            )
                            fig.suptitle(
                                f"{ds}: Row-normalized confusion matrices (SDIV vs. CCE, noise={rate:.0%})",
                                y=0.99,
                            )
                            fig.tight_layout(rect=(0, 0, 1, 0.94))
                            fig.savefig(
                                err_plot_dir
                                / f"{ds}_noise{rate:g}_confusion_sdiv_vs_cce.png",
                                dpi=220,
                            )
                            plt.close(fig)


def attack_grid_plots(summary: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = out / "validation_fgsm_heatmaps"
    root.mkdir(parents=True, exist_ok=True)
    for (ds, rate, eps), frame in summary.groupby(["dataset", "noise_rate", "epsilon"]):
        s = frame[frame.loss.eq("SDIV")]
        if s.empty:
            continue
        pivot = (
            s.pivot(index="beta", columns="lambda", values="validation_accuracy")
            .sort_index()
            .sort_index(axis=1)
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(pivot.to_numpy(), vmin=0, vmax=1, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(pivot.columns)), [f"{v:g}" for v in pivot.columns])
        ax.set_yticks(range(len(pivot.index)), [f"{v:g}" for v in pivot.index])
        ax.set_xlabel("λ")
        ax.set_ylabel("β")
        ax.set_title(
            f"{ds}: validation FGSM accuracy; training-label noise={rate:.0%}, ε={eps*255:g}/255"
        )
        for i in range(len(pivot.index)):
            for j in range(len(pivot.columns)):
                v = pivot.iloc[i, j]
                if pd.notna(v):
                    ax.text(
                        j,
                        i,
                        f"{v:.1%}",
                        ha="center",
                        va="center",
                        fontsize=8,
                        color="white" if v < 0.55 else "black",
                    )
        fig.colorbar(im, ax=ax, label="Mean validation accuracy across 5 folds")
        fig.tight_layout()
        fig.savefig(
            root / f"{ds}_noise{rate:g}_eps{eps*255:g}_sdiv_heatmap.png", dpi=220
        )
        plt.close(fig)


def write_results_index(out: Path, names: list[str], payload: dict) -> None:
    lines = [
        "# Noise + FGSM CV5 results index",
        "",
        "This directory contains outputs from the run recorded in `run_manifest.json`.",
        "The held-out test set was not used to select SDIV hyperparameters.",
        "",
        "## Protocol",
        "",
        f"- Datasets: {', '.join(names)}.",
        f"- Training-label noise rates: {', '.join(f'{x:.0%}' for x in payload['noise_rates'])}.",
        f"- FGSM epsilon: {', '.join(f'{x:g}/255' for x in [v * 255 for v in payload['fgsm_eps']])} (image datasets only).",
        "- Five-fold stratified validation; final refit on development data; one held-out test evaluation.",
        "- Test uncertainty is example-level bootstrap SE/95% percentile CI conditional on the fitted model; it is not between-seed SE.",
        "- No PGD was run. Pixel-space FGSM does not apply to Emotion or PubMedQA.",
        "",
        "## Main files",
        "",
        "- `all_datasets_noise_fgsm_cv.xlsx`: combined workbook (CV summaries, final test metrics, FGSM metrics, error analysis, and SDIV-vs-baselines comparison).",
        "- `all_datasets_cv5_noise_validation.csv`: per-fold-aggregated validation results.",
        "- `all_datasets_cv5_noise_selected.csv`: SDIV validation selection at each noise rate.",
        "- `all_datasets_cv5_fgsm_validation.csv`: fold validation FGSM grid (image datasets).",
        "- `all_datasets_cv5_fgsm_selected.csv`: SDIV validation selection at each noise-rate/epsilon pair.",
        "- `all_datasets_final_noise_test_metrics.csv`: held-out test accuracy after noisy-label training.",
        "- `all_datasets_final_fgsm_test_metrics.csv`: held-out FGSM test accuracy.",
        "- `all_datasets_class_error_analysis.csv`: class-level error counts and rates.",
        "- `all_datasets_error_analysis_summary.csv`: macro/worst-class error and top confusion pairs.",
        "- `all_datasets_sdiv_vs_baselines.csv`: SDIV accuracy gain and relative error reduction vs. CCE and best baseline.",
        "- `validation_fgsm_heatmaps/`: SDIV beta/lambda validation heatmaps per noise rate and epsilon.",
        "- `<dataset>/`: validation curves and per-dataset CSVs; `final/<dataset>/`: vertical bar plots, overlaid/faceted line plots, FGSM bar plots, confusion matrices, class error heatmaps, predictions, and CSVs.",
        "- `logs/`: individual fold, shard, and final-refit worker logs.",
        "",
        "## Completeness",
        "",
        "Confirm `run_manifest.json` has `status: complete` and inspect the per-dataset CSVs for exact values before making claims.",
        "",
    ]
    (out / "RESULTS_INDEX.md").write_text("\n".join(lines), encoding="utf-8")


def export_combined(args, ready_names: list[str], payload: dict, is_full: bool) -> None:
    """Export combined CSVs and Excel workbook for all aggregated/finalized datasets."""
    if not ready_names:
        return
    summaries, selecteds, attack_summaries, attack_selecteds = [], [], [], []
    final_noise, final_fgsm, final_errors = [], [], []
    err_summaries, sdiv_comps = [], []

    for ds in ready_names:
        d = args.out / ds
        if (d / "cv5_validation_summary.csv").is_file():
            summaries.append(pd.read_csv(d / "cv5_validation_summary.csv"))
        if (d / "cv5_selected_configurations.csv").is_file():
            selecteds.append(pd.read_csv(d / "cv5_selected_configurations.csv"))
        if (d / "cv5_fgsm_validation_summary.csv").is_file():
            attack_summaries.append(pd.read_csv(d / "cv5_fgsm_validation_summary.csv"))
        if (d / "cv5_fgsm_selected_configurations.csv").is_file():
            attack_selecteds.append(pd.read_csv(d / "cv5_fgsm_selected_configurations.csv"))
        for filename, target in (
            ("final_test_metrics.csv", final_noise),
            ("final_test_fgsm_metrics.csv", final_fgsm),
            ("class_error_analysis.csv", final_errors),
            ("error_analysis_summary.csv", err_summaries),
            ("sdiv_vs_baselines_comparison.csv", sdiv_comps),
        ):
            src = args.out / "final" / ds / filename
            if src.is_file():
                target.append(pd.read_csv(src))

    summary_df = pd.concat(summaries, ignore_index=True) if summaries else pd.DataFrame()
    selected_df = pd.concat(selecteds, ignore_index=True) if selecteds else pd.DataFrame()
    attack_summary_df = (
        pd.concat(attack_summaries, ignore_index=True)
        if attack_summaries
        else pd.DataFrame()
    )
    attack_selected_df = (
        pd.concat(attack_selecteds, ignore_index=True)
        if attack_selecteds
        else pd.DataFrame()
    )
    err_summary_df = (
        pd.concat(err_summaries, ignore_index=True) if err_summaries else pd.DataFrame()
    )
    sdiv_comp_df = (
        pd.concat(sdiv_comps, ignore_index=True) if sdiv_comps else pd.DataFrame()
    )

    if not summary_df.empty:
        atomic_csv(summary_df, args.out / "all_datasets_cv5_noise_validation.csv")
    if not selected_df.empty:
        atomic_csv(selected_df, args.out / "all_datasets_cv5_noise_selected.csv")
    if not attack_summary_df.empty:
        atomic_csv(attack_summary_df, args.out / "all_datasets_cv5_fgsm_validation.csv")
    if not attack_selected_df.empty:
        atomic_csv(attack_selected_df, args.out / "all_datasets_cv5_fgsm_selected.csv")
    if final_noise:
        atomic_csv(
            pd.concat(final_noise, ignore_index=True),
            args.out / "all_datasets_final_noise_test_metrics.csv",
        )
    if final_fgsm:
        atomic_csv(
            pd.concat(final_fgsm, ignore_index=True),
            args.out / "all_datasets_final_fgsm_test_metrics.csv",
        )
    if final_errors:
        atomic_csv(
            pd.concat(final_errors, ignore_index=True),
            args.out / "all_datasets_class_error_analysis.csv",
        )
    if not err_summary_df.empty:
        atomic_csv(err_summary_df, args.out / "all_datasets_error_analysis_summary.csv")
    if not sdiv_comp_df.empty:
        atomic_csv(sdiv_comp_df, args.out / "all_datasets_sdiv_vs_baselines.csv")

    xlsx_path = args.out / "all_datasets_noise_fgsm_cv.xlsx"
    tmp_xlsx = xlsx_path.with_name(f".{xlsx_path.stem}.{os.getpid()}.tmp.xlsx")
    with pd.ExcelWriter(tmp_xlsx, engine="openpyxl") as w:
        if not summary_df.empty:
            summary_df.to_excel(w, sheet_name="fold_validation_summary", index=False)
        if not selected_df.empty:
            selected_df.to_excel(w, sheet_name="validation_selected", index=False)
        if not attack_summary_df.empty:
            attack_summary_df.to_excel(w, sheet_name="fgsm_fold_summary", index=False)
            attack_selected_df.to_excel(w, sheet_name="fgsm_selected", index=False)
        if not sdiv_comp_df.empty:
            sdiv_comp_df.to_excel(w, sheet_name="sdiv_vs_baselines", index=False)
        if not err_summary_df.empty:
            err_summary_df.to_excel(w, sheet_name="error_analysis_summary", index=False)
        for ds in ready_names:
            d = args.out / "final" / ds / "final_test_metrics.csv"
            if d.is_file():
                pd.read_csv(d).to_excel(w, sheet_name=f"{ds}_test"[:31], index=False)
            d = args.out / "final" / ds / "final_test_fgsm_metrics.csv"
            if d.is_file():
                pd.read_csv(d).to_excel(w, sheet_name=f"{ds}_FGSM"[:31], index=False)
            d = args.out / "final" / ds / "class_error_analysis.csv"
            if d.is_file():
                pd.read_csv(d).to_excel(w, sheet_name=f"{ds}_errors"[:31], index=False)
    os.replace(tmp_xlsx, xlsx_path)

    write_results_index(args.out, ready_names, payload)
    status = "complete" if is_full else "partial"
    atomic_json(
        args.out / "run_manifest.json",
        {
            "status": status,
            "completed_datasets": ready_names,
            "signature": args.signature,
            "config": payload,
            "protocol": (
                "training-only symmetric uniform label corruption; 5-fold stratified validation; "
                "per-rate SDIV selection on validation; final refit on full official development pool; "
                "independent test once; FGSM only for image datasets; no PGD-10"
            ),
        },
    )
    print(
        f"[EXPORT {'COMPLETE' if is_full else 'SNAPSHOT'}] datasets={ready_names} -> {xlsx_path}",
        flush=True,
    )


def resolve_devices(gpu_ids_arg: str) -> list[str]:
    if gpu_ids_arg:
        devices = [x.strip() for x in gpu_ids_arg.split(",") if x.strip()]
    elif os.environ.get("CUDA_VISIBLE_DEVICES"):
        devices = [
            x.strip()
            for x in os.environ["CUDA_VISIBLE_DEVICES"].split(",")
            if x.strip() and x.strip() != "-1"
        ]
    else:
        import torch

        devices = [str(i) for i in range(torch.cuda.device_count())]
    if not devices:
        raise RuntimeError(
            "No CUDA devices visible; this full CV workload requires a GPU"
        )
    return devices


def is_fold_complete(args, ds: str, fold: int) -> bool:
    if not args.resume:
        return False
    out = args.out / "folds" / ds / f"fold{fold}"
    manifest_path = out / "run_manifest.json"
    metrics_path = out / "fold_metrics.csv"
    if not (manifest_path.is_file() and metrics_path.is_file()):
        return False
    if ds in VISION and not (out / "fgsm_validation_metrics.csv").is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        manifest.get("status") == "complete"
        and manifest.get("signature") == args.signature
    )


def is_shard_complete(args, ds: str, fold: int, rate: float) -> bool:
    if is_fold_complete(args, ds, fold):
        return True
    if not args.resume:
        return False
    shard_dir = args.out / "folds" / ds / f"fold{fold}" / "shards"
    slug = shard_slug(rate)
    manifest_path = shard_dir / f"{slug}_manifest.json"
    metrics_path = shard_dir / f"{slug}_metrics.csv"
    if not (manifest_path.is_file() and metrics_path.is_file()):
        return False
    if ds in VISION and not (shard_dir / f"{slug}_fgsm.csv").is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        manifest.get("status") == "complete"
        and manifest.get("signature") == args.signature
    )


def is_final_complete(args, ds: str) -> bool:
    if not args.resume:
        return False
    directory = args.out / "final" / ds
    manifest_path = directory / "final_manifest.json"
    if not (manifest_path.is_file() and (directory / "final_test_metrics.csv").is_file()):
        return False
    if ds in VISION and not (directory / "final_test_fgsm_metrics.csv").is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    return (
        manifest.get("status") == "complete"
        and manifest.get("signature") == args.signature
    )


def tail_file(path: Path, n_lines: int = 35) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(lines[-n_lines:])
    except Exception as exc:
        return f"<unable to read {path}: {exc}>"


def terminate_workers(active: dict) -> None:
    for _slot, (proc, _task, _log, _fh) in list(active.items()):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and any(
        proc.poll() is None for proc, _, _, _ in active.values()
    ):
        time.sleep(0.2)
    for _slot, (proc, _task, _log, fh) in list(active.items()):
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()
        try:
            fh.close()
        except Exception:
            pass
    active.clear()


def run_dynamic_gpu_pool(
    devices: list[str],
    workers_per_gpu: int,
    initial_tasks: list,
    make_cmd,
    make_log_path,
    on_task_done,
    cwd: Path,
    continue_on_error: bool = False,
) -> None:
    if not initial_tasks:
        print("[POOL] All tasks already complete; skipping.", flush=True)
        return

    slots = [
        (gpu, slot_idx)
        for slot_idx in range(workers_per_gpu)
        for gpu in devices
    ]
    total_slots = len(slots)
    threads_per_worker = str(max(1, min(8, (os.cpu_count() or 8) // total_slots)))

    pending = list(initial_tasks)
    active: dict[tuple[str, int], tuple[subprocess.Popen, object, Path, object]] = {}
    failures: list[tuple[object, int, Path]] = []
    finished = 0
    total_scheduled = len(pending)
    start = time.monotonic()

    def launch(slot: tuple[str, int], task) -> None:
        gpu, slot_idx = slot
        cmd = make_cmd(task)
        env = {
            **os.environ,
            "CUDA_VISIBLE_DEVICES": gpu,
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", threads_per_worker),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS", threads_per_worker),
        }
        log = make_log_path(gpu, slot_idx, task)
        log.parent.mkdir(parents=True, exist_ok=True)
        fh = log.open("a", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=fh,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        active[slot] = (proc, task, log, fh)
        print(f"[GPU {gpu}#{slot_idx}] START {task}; log={log}", flush=True)

    try:
        for i, slot in enumerate(slots):
            if not pending:
                break
            launch(slot, pending.pop(0))
            if workers_per_gpu > 1 and i + 1 < len(slots) and pending:
                time.sleep(1.5)

        while active:
            progressed = False
            for slot in list(active.keys()):
                proc, task, log, fh = active[slot]
                code = proc.poll()
                if code is None:
                    continue
                progressed = True
                active.pop(slot)
                fh.close()
                gpu, slot_idx = slot
                if code != 0:
                    snippet = tail_file(log, 35)
                    print(
                        f"\n[GPU {gpu}#{slot_idx}] FAILED ({code}): {task}\n"
                        f"--- Last lines of {log} ---\n{snippet}\n"
                        f"--- End log ---\n",
                        flush=True,
                    )
                    failures.append((task, code, log))
                    if not continue_on_error:
                        terminate_workers(active)
                        raise RuntimeError(
                            f"Worker failed ({code}): {task}; inspect {log}; resume with --resume"
                        )
                else:
                    finished += 1
                    elapsed_h = (time.monotonic() - start) / 3600.0
                    print(
                        f"[GPU {gpu}#{slot_idx}] DONE {task} ({finished}/{total_scheduled}) elapsed={elapsed_h:.2f}h",
                        flush=True,
                    )
                    new_tasks = on_task_done(task) or []
                    if new_tasks:
                        pending = list(new_tasks) + pending
                        total_scheduled += len(new_tasks)

                if pending:
                    launch(slot, pending.pop(0))

            for slot in slots:
                if slot not in active and pending:
                    launch(slot, pending.pop(0))

            if not progressed:
                time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[POOL] Interrupted; terminating active GPU workers...", flush=True)
        terminate_workers(active)
        raise
    except Exception:
        terminate_workers(active)
        raise

    if failures:
        summary_msg = "; ".join(f"{t} (exit={c}, log={l})" for t, c, l in failures)
        raise RuntimeError(
            f"Run completed with {len(failures)} failure(s): {summary_msg}; resume with --resume"
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--runner",
        type=Path,
        default=Path(__file__).with_name("aaai27_reproducible_experiments.py"),
    )
    p.add_argument("--splits", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--datasets", default=",".join(ALL))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--noise-rates", default="0,.1,.2,.3,.4")
    p.add_argument("--fgsm-eps", default="0,1/255,2/255,4/255,8/255")
    p.add_argument("--gpu-ids", default="")
    p.add_argument(
        "--workers-per-gpu",
        type=int,
        default=int(os.getenv("CV5_WORKERS_PER_GPU", "1")),
        help="Concurrent workers per GPU (e.g., 3 on H100 80GB when VRAM/util is low).",
    )
    p.add_argument(
        "--shard-noise-rates",
        action="store_true",
        default=os.getenv("CV5_SHARD_NOISE_RATES", "0") == "1",
        help="Shard pending folds across noise rates (auto-enabled when --workers-per-gpu > 1).",
    )
    p.add_argument(
        "--no-shard-noise-rates",
        action="store_true",
        help="Disable noise-rate sharding even when --workers-per-gpu > 1.",
    )
    p.add_argument(
        "--export-ready-only",
        action="store_true",
        help="Only aggregate, plot, finalize, and export datasets that already have 5/5 completed folds.",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Let remaining workers finish if one fails, then report all failures.",
    )
    p.add_argument("--worker-dataset")
    p.add_argument("--worker-fold", type=int)
    p.add_argument("--worker-noise-rate", type=float)
    p.add_argument("--worker-final-dataset")
    a = p.parse_args()

    if a.workers_per_gpu < 1:
        raise ValueError("--workers-per-gpu must be >= 1")
    if a.workers_per_gpu > 1 and not a.no_shard_noise_rates:
        a.shard_noise_rates = True

    a.runner = a.runner.resolve()
    a.splits = a.splits.resolve()
    a.out = a.out.resolve()

    names = [x.strip().lower() for x in a.datasets.split(",") if x.strip()]
    rates = [float(x) for x in a.noise_rates.split(",")]
    eps = []
    for x in a.fgsm_eps.split(","):
        if "/" in x:
            n, d = x.split("/", 1)
            eps.append(float(n) / float(d))
        else:
            eps.append(float(x))

    if set(names) - set(ALL) or len(set(names)) != len(names):
        raise ValueError("Invalid/duplicate dataset names")
    if any(not 0 <= x < 1 for x in rates) or len(set(rates)) != len(rates):
        raise ValueError("Noise rates must be unique in [0,1)")
    if any(x < 0 for x in eps) or len(set(eps)) != len(eps):
        raise ValueError("FGSM epsilon values must be unique and nonnegative")
    a.noise_rates, a.fgsm_eps = rates, eps

    hf_home, hf_datasets_cache, hf_hub_cache = resolve_hf_caches()
    os.environ.update(
        {
            "HF_HUB_OFFLINE": "1",
            "HF_DATASETS_OFFLINE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "AAAI27_REQUIRE_PROCESSED_DATA": "1",
            "AAAI27_DATA": resolve_default_path(
                "AAAI27_DATA",
                [
                    "/workspace/aaai27_run_retry1/data",
                    "/workspace/orkspace/aaai27_run_retry1/data",
                ],
            ),
            "HF_HOME": hf_home,
            "HF_DATASETS_CACHE": hf_datasets_cache,
            "HUGGINGFACE_HUB_CACHE": hf_hub_cache,
            "AAAI27_OUT": str(a.out),
        }
    )

    split_manifest = a.splits / "cv5_manifest.json"
    if not split_manifest.is_file():
        raise FileNotFoundError(
            f"Missing CV splits {split_manifest}; run prepare_cv5_splits.py first"
        )
    for ds in names:
        for required in (
            a.splits / ds / "split_manifest.json",
            a.splits / ds / "fold_indices.npz",
        ):
            if not required.is_file():
                raise FileNotFoundError(f"Missing dataset split artifact: {required}")

    payload = {
        "runner_sha256": sha256(a.runner),
        "driver_sha256": DRIVER_SIGNATURE_SHA256,
        "split_manifest_sha256": sha256(split_manifest),
        "revision": REVISION,
        "dataset_split_sha256": {
            ds: {
                "manifest": sha256(a.splits / ds / "split_manifest.json"),
                "indices": sha256(a.splits / ds / "fold_indices.npz"),
            }
            for ds in names
        },
        "seed": a.seed,
        "dropout": a.dropout,
        "datasets": names,
        "noise_rates": rates,
        "fgsm_eps": eps,
    }
    a.signature = hashlib.sha256(
        json.dumps(payload, sort_keys=True).encode()
    ).hexdigest()
    a.out.mkdir(parents=True, exist_ok=True)

    # Worker entrypoints
    if a.worker_dataset:
        if a.worker_dataset not in names or a.worker_fold not in range(5):
            raise ValueError("Invalid worker dataset/fold")
        worker(a)
        return

    if a.worker_final_dataset:
        ds = a.worker_final_dataset
        if ds not in names:
            raise ValueError("Invalid worker final dataset")
        selected = pd.read_csv(a.out / ds / "cv5_selected_configurations.csv")
        attack_sel_path = a.out / ds / "cv5_fgsm_selected_configurations.csv"
        attack_selected = (
            pd.read_csv(attack_sel_path) if attack_sel_path.is_file() else pd.DataFrame()
        )
        r = load_runner(a.runner)
        final_test(a, r, ds, selected, attack_selected, a.signature)
        return

    print(
        f"[CACHE] HF_HOME={hf_home} | HF_DATASETS_CACHE={hf_datasets_cache} | HUGGINGFACE_HUB_CACHE={hf_hub_cache}",
        flush=True,
    )

    devices = resolve_devices(a.gpu_ids)
    logdir = a.out / "logs"
    logdir.mkdir(exist_ok=True)
    script_path = Path(__file__).resolve()

    base_cmd = [
        sys.executable,
        str(script_path),
        "--runner",
        str(a.runner),
        "--splits",
        str(a.splits),
        "--out",
        str(a.out),
        "--datasets",
        ",".join(names),
        "--seed",
        str(a.seed),
        "--dropout",
        str(a.dropout),
        "--noise-rates",
        ",".join(map(str, rates)),
        "--fgsm-eps",
        ",".join(map(str, eps)),
    ]
    if a.resume:
        base_cmd.append("--resume")

    # Merge any folds whose shards already finished in an earlier interrupted run
    for ds in names:
        for f in range(5):
            if not is_fold_complete(a, ds, f) and all(
                is_shard_complete(a, ds, f, r_val) for r_val in rates
            ):
                merge_fold_shards(a, ds, f)

    aggregated_datasets: set[str] = set()
    final_tasks: list[tuple] = []
    cv_tasks: list[tuple] = []
    skipped_folds = 0

    for ds in names:
        fold_done = [is_fold_complete(a, ds, f) for f in range(5)]
        skipped_folds += sum(fold_done)
        if all(fold_done):
            aggregate_dataset(a, ds)
            aggregated_datasets.add(ds)
            if is_final_complete(a, ds):
                build_dataset_error_analysis(a.out, ds)
                final_plots(a.out, [ds])
            else:
                final_tasks.append(("final", ds))
        elif not a.export_ready_only:
            for f in range(5):
                if fold_done[f]:
                    continue
                if a.shard_noise_rates:
                    for r_val in rates:
                        if not is_shard_complete(a, ds, f, r_val):
                            cv_tasks.append(("shard", ds, f, r_val))
                else:
                    cv_tasks.append(("fold", ds, f))

    if skipped_folds:
        print(
            f"[CV] Resuming: {skipped_folds}/{len(names) * 5} folds already complete; "
            f"aggregated ready datasets: {sorted(aggregated_datasets)}",
            flush=True,
        )
    if aggregated_datasets:
        export_combined(
            a,
            [d for d in names if d in aggregated_datasets],
            payload,
            is_full=False,
        )

    initial_tasks = final_tasks + cv_tasks
    print(
        f"[SCHEDULER] GPUs={devices} workers_per_gpu={a.workers_per_gpu} "
        f"(total_slots={len(devices) * a.workers_per_gpu}) shard_noise_rates={a.shard_noise_rates} "
        f"initial_final_tasks={len(final_tasks)} initial_cv_tasks={len(cv_tasks)}",
        flush=True,
    )

    def make_cmd(task):
        kind = task[0]
        if kind == "final":
            return base_cmd + ["--worker-final-dataset", task[1]]
        if kind == "fold":
            return base_cmd + ["--worker-dataset", task[1], "--worker-fold", str(task[2])]
        if kind == "shard":
            return base_cmd + [
                "--worker-dataset",
                task[1],
                "--worker-fold",
                str(task[2]),
                "--worker-noise-rate",
                str(task[3]),
            ]
        raise ValueError(f"Unknown task: {task}")

    def make_log_path(gpu, slot_idx, task):
        kind = task[0]
        if kind == "final":
            return logdir / f"final_{task[1]}_gpu{gpu}.log"
        if kind == "fold":
            return logdir / f"{task[1]}_fold{task[2]}_gpu{gpu}.log"
        if kind == "shard":
            return logdir / f"{task[1]}_fold{task[2]}_{shard_slug(task[3])}_gpu{gpu}s{slot_idx}.log"
        raise ValueError(f"Unknown task: {task}")

    def on_task_done(task):
        kind = task[0]
        unlocked = []
        if kind == "shard":
            _, ds, f, _r_val = task
            if not is_fold_complete(a, ds, f) and all(
                is_shard_complete(a, ds, f, rv) for rv in rates
            ):
                merge_fold_shards(a, ds, f)
                if ds not in aggregated_datasets and all(
                    is_fold_complete(a, ds, k) for k in range(5)
                ):
                    aggregate_dataset(a, ds)
                    aggregated_datasets.add(ds)
                    if not is_final_complete(a, ds):
                        unlocked.append(("final", ds))
        elif kind == "fold":
            _, ds, _f = task
            if ds not in aggregated_datasets and all(
                is_fold_complete(a, ds, k) for k in range(5)
            ):
                aggregate_dataset(a, ds)
                aggregated_datasets.add(ds)
                if not is_final_complete(a, ds):
                    unlocked.append(("final", ds))
        elif kind == "final":
            export_combined(
                a,
                [d for d in names if d in aggregated_datasets],
                payload,
                is_full=False,
            )
        return unlocked

    run_dynamic_gpu_pool(
        devices=devices,
        workers_per_gpu=a.workers_per_gpu,
        initial_tasks=initial_tasks,
        make_cmd=make_cmd,
        make_log_path=make_log_path,
        on_task_done=on_task_done,
        cwd=script_path.parent,
        continue_on_error=a.continue_on_error,
    )

    if a.export_ready_only:
        ready = [d for d in names if d in aggregated_datasets]
        export_combined(a, ready, payload, is_full=(len(ready) == len(names)))
        print(f"[DONE READY EXPORT] Exported datasets={ready} -> {a.out}", flush=True)
        return

    for ds in names:
        if ds not in aggregated_datasets:
            aggregate_dataset(a, ds)
            aggregated_datasets.add(ds)
        build_dataset_error_analysis(a.out, ds)
        final_plots(a.out, [ds])
    export_combined(a, names, payload, is_full=True)
    print(f"[DONE] Noise CV and image FGSM outputs: {a.out}", flush=True)


if __name__ == "__main__":
    main()