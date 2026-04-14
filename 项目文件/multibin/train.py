#!/usr/bin/env python3
"""
Phase 1: train on data_group high (optionally + mid). Phase 2: fine-tune on low.

Usage (from project root):
  python -m multibin.train --csv new_data/bin-sensors-ubidots-historical.csv \\
    --meta multibin/bin_meta.csv --edges multibin/edges.csv

First run: python build_bin_metadata.py && python build_spatial_graph.py
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from multibin.bin_metadata import bin_id_for_description, load_bin_meta
from multibin.dataset import (
    apply_minmax_and_td_log,
    build_dataset_for_bins,
    collect_train_features_for_scaler,
    collect_train_td_for_norm,
    load_master_csv,
    prepare_bins_raw,
    windows_for_bin_split,
)
from multibin.evaluate import macro_by_group, per_bin_metrics, run_inference, save_results
from multibin.graph import load_edges_as_adj
from multibin.model_tise_gat import TISELSTMGAT


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_one_epoch(model, loader, opt, crit, x_mean, device):
    model.train()
    total, n = 0.0, 0
    for x_feat, delta_t, y, bid in loader:
        x_feat = x_feat.to(device)
        delta_t = delta_t.to(device)
        y = y.to(device)
        bid = bid.to(device)
        opt.zero_grad()
        pred = model(x_feat, delta_t, x_mean, bid)
        loss = crit(pred, y)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total += loss.item() * x_feat.size(0)
        n += x_feat.size(0)
    return total / max(n, 1)


@torch.no_grad()
def eval_loss(model, loader, crit, x_mean, device):
    model.eval()
    total, n = 0.0, 0
    for x_feat, delta_t, y, bid in loader:
        x_feat = x_feat.to(device)
        delta_t = delta_t.to(device)
        y = y.to(device)
        bid = bid.to(device)
        pred = model(x_feat, delta_t, x_mean, bid)
        loss = crit(pred, y)
        total += loss.item() * x_feat.size(0)
        n += x_feat.size(0)
    return total / max(n, 1)


def collect_scaled_train_x_mean(bins, look_back, group_filter: set[str] | None):
    feats = []
    F = None
    for b in bins:
        if group_filter is not None and b.data_group not in group_filter:
            continue
        for start in windows_for_bin_split(b, look_back, "train"):
            w = b.features[start : start + look_back]
            feats.append(w.reshape(-1, w.shape[-1]))
            F = w.shape[-1]
    if not feats:
        return np.zeros(F or 0)
    return np.concatenate(feats, axis=0).mean(axis=0)


def make_balanced_sampler(ds, bins, low_weight_boost: float = 3.0):
    weights = []
    for bi, start in ds._indices:
        g = bins[bi].data_group
        w = low_weight_boost if g == "low" else 1.0
        weights.append(w)
    w = torch.DoubleTensor(weights)
    w = w / w.sum()
    return WeightedRandomSampler(w, num_samples=len(w), replacement=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", type=Path, default=Path("new_data/bin-sensors-ubidots-historical.csv"))
    ap.add_argument("--meta", type=Path, default=Path("multibin/bin_meta.csv"))
    ap.add_argument("--edges", type=Path, default=Path("multibin/edges.csv"))
    ap.add_argument("--look-back", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--epochs-p1", type=int, default=80)
    ap.add_argument("--epochs-p2", type=int, default=40)
    ap.add_argument("--lr-p1", type=float, default=5e-4)
    ap.add_argument("--lr-p2", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--phase1-groups", type=str, default="high", help="comma: high,mid")
    ap.add_argument("--phase2-groups", type=str, default="low")
    ap.add_argument("--no-gat", action="store_true")
    ap.add_argument("--no-tise", action="store_true")
    ap.add_argument("--phase2-freeze-backbone", action="store_true")
    ap.add_argument("--results", type=Path, default=Path("multibin/results_multibin.csv"))
    ap.add_argument("--ckpt", type=Path, default=Path("multibin/checkpoint.pt"))
    ap.add_argument("--skip-phase2", action="store_true")
    args = ap.parse_args()

    device = pick_device()
    print("Device:", device)

    meta = load_bin_meta(args.meta)
    n_bins = int(meta["bin_id"].max()) + 1
    desc_to_id = bin_id_for_description(meta)

    g1 = set(s.strip() for s in args.phase1_groups.split(",") if s.strip())
    g2 = set(s.strip() for s in args.phase2_groups.split(",") if s.strip())

    print("Loading CSV...")
    df = load_master_csv(args.csv)

    all_bins = prepare_bins_raw(df, meta, desc_to_id, group_filter=None)
    high_for_scale = [b for b in all_bins if b.data_group in g1]
    if not high_for_scale:
        raise SystemExit(f"No bins for scaler fit in groups {g1}. Check meta vs CSV.")

    lb = args.look_back
    feat_mat = collect_train_features_for_scaler(high_for_scale, lb)
    if len(feat_mat) == 0:
        raise SystemExit("No training windows for scaler; increase data or lower look_back.")
    feat_min = feat_mat.min(axis=0)
    feat_max = feat_mat.max(axis=0)

    td_vals = collect_train_td_for_norm(high_for_scale, lb)
    log_td = np.log1p(np.maximum(td_vals, 0))
    td_log_min, td_log_max = float(log_td.min()), float(log_td.max())

    bins_scaled = copy.deepcopy(all_bins)
    apply_minmax_and_td_log(bins_scaled, feat_min, feat_max, td_log_min, td_log_max)
    x_mean_np = collect_scaled_train_x_mean(bins_scaled, lb, group_filter=g1)
    x_mean_t = torch.tensor(x_mean_np, dtype=torch.float32, device=device)

    phase1_bins = [b for b in bins_scaled if b.data_group in g1]
    phase2_bins = [b for b in bins_scaled if b.data_group in g2]

    train_ds = build_dataset_for_bins(phase1_bins, lb, "train")
    val_ds = build_dataset_for_bins(phase1_bins, lb, "val")
    if len(train_ds) == 0 or len(val_ds) == 0:
        raise SystemExit("Phase1 train/val empty: check group filters and time splits.")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    adj = load_edges_as_adj(n_bins, args.edges, device=device)
    n_feat = phase1_bins[0].features.shape[1]

    model = TISELSTMGAT(
        n_bins=n_bins,
        n_features=n_feat,
        adj=adj,
        use_tise=not args.no_tise,
        use_gat=not args.no_gat,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr_p1, weight_decay=1e-3)
    crit = nn.MSELoss()
    best_val = float("inf")
    best_state = None
    bad = 0

    print("Phase 1 training...")
    for ep in range(1, args.epochs_p1 + 1):
        tr = train_one_epoch(model, train_loader, opt, crit, x_mean_t, device)
        va = eval_loss(model, val_loader, crit, x_mean_t, device)
        if va < best_val:
            best_val = va
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0:
            print(f"  P1 ep {ep}  train {tr:.6f}  val {va:.6f}")
        if bad >= args.patience:
            print("  Early stop phase 1")
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": best_state or model.state_dict(),
            "feat_min": feat_min,
            "feat_max": feat_max,
            "td_log_min": td_log_min,
            "td_log_max": td_log_max,
            "x_mean": x_mean_np,
            "n_feat": n_feat,
            "look_back": lb,
        },
        args.ckpt,
    )
    print("Saved checkpoint", args.ckpt)

    if args.skip_phase2 or not phase2_bins:
        if not phase2_bins:
            print("No phase2 bins; skipping fine-tune.")
    else:
        print("Phase 2 fine-tune on", g2, "...")
        if args.phase2_freeze_backbone:
            for p in model.tise.parameters():
                p.requires_grad = False
            for p in model.decay_gating.parameters():
                p.requires_grad = False
            for p in model.lstm.parameters():
                p.requires_grad = False
        p2_train = build_dataset_for_bins(phase2_bins, lb, "train")
        p2_val = build_dataset_for_bins(phase2_bins, lb, "val")
        if len(p2_train) > 0 and len(p2_val) > 0:
            sampler = make_balanced_sampler(p2_train, phase2_bins)
            p2_tr_loader = DataLoader(
                p2_train, batch_size=args.batch_size, sampler=sampler, drop_last=False
            )
            p2_va_loader = DataLoader(p2_val, batch_size=args.batch_size, shuffle=False)
            opt = torch.optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=args.lr_p2,
                weight_decay=1e-3,
            )
            best_val2 = float("inf")
            best_state2 = None
            bad2 = 0
            for ep in range(1, args.epochs_p2 + 1):
                train_one_epoch(model, p2_tr_loader, opt, crit, x_mean_t, device)
                va = eval_loss(model, p2_va_loader, crit, x_mean_t, device)
                if va < best_val2:
                    best_val2 = va
                    best_state2 = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    bad2 = 0
                else:
                    bad2 += 1
                if ep == 1 or ep % 10 == 0:
                    print(f"  P2 ep {ep}  val {va:.6f}")
                if bad2 >= args.patience:
                    break
            if best_state2 is not None:
                model.load_state_dict({k: v.to(device) for k, v in best_state2.items()})

    # Evaluate on all bins test split (macro by group)
    test_bins = [b for b in bins_scaled if b.data_group in ("high", "mid", "low")]
    test_ds = build_dataset_for_bins(test_bins, lb, "test")
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)
    preds, tars, bids = run_inference(model, test_loader, x_mean_t, device)
    pb = per_bin_metrics(preds, tars, bids)
    by_g, glob = macro_by_group(pb, meta)
    print("\nMacro by group:")
    print(by_g.to_string(index=False))
    print("Weighted (by bin n):", glob)
    save_results(args.results, pb, by_g, glob)
    print("Wrote results under", args.results.parent)


if __name__ == "__main__":
    main()
