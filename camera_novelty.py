#!/usr/bin/env python3
"""
camera_novelty.py
=================
Can the device tell that it is on a camera it was not trained on? (Cross-camera report,
``overnight/CROSS_CAMERA_REPORT.md`` §8 idea 1; REPORT §10.21.) The frozen models rank
patients well on unseen cameras but their cutoff does not travel, so a new camera needs the
site protocol (``site_calibrate.py``). A device that notices an unfamiliar camera can ask for
that calibration itself, and can notice when a calibrated site's camera changes.

Method (fixed before it ran):
- Each fold's frozen network (seed 0) embeds photos with its trunk (``RetinaReachNet.embed``,
  the trainers' evaluation transform).
- A Gaussian with Ledoit-Wolf covariance is fitted to the embeddings of that fold's own
  training photos: the phone's (its handheld split) and the Canon's (the tabletop split,
  3,000 of its training photos drawn at random). A photo's novelty is its Mahalanobis distance.
- Photo flag: distance above the 99th percentile of the fold's validation photos (phone and
  Canon), so about 1 % of photos from the training cameras are flagged by construction.
- Site flag: a site sends its first n photos (n = 10 or 25, drawn at random from one camera);
  it is flagged when their median distance exceeds the 99th percentile of that median over
  2,000 validation sites (1,000 phone, 1,000 Canon).
- Judged on the fold's held-out phone and Canon test photos (familiar) and on BRSET Nikon,
  DDR and APTOS (unfamiliar; DDR and APTOS 3,000 photos each, drawn at random).

    python camera_novelty.py embed --checkpoints 'ck_cv_mixed/fold*/seed0.pt' --runs exp_cv_mixed \\
        --mbrset-root M --brset-root B --ddr-root D --aptos-root A --out exp_novelty
    python camera_novelty.py analyze --emb exp_novelty --runs exp_cv_mixed --out exp_novelty

Messidor-2 is never embedded (REPORT §10.20).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SEED = 20261216
N_CANON_TRAIN = 3000
N_UNSEEN = 3000
SITE_N = (10, 25)
SITE_DRAWS = 2000
Q = 0.99
FAMILIAR = ("phone_test", "canon_test")
UNFAMILIAR = ("brset_nikon", "ddr", "aptos")


# --------------------------------------------------------------------------- #
# analysis (CPU)
# --------------------------------------------------------------------------- #
def fit_reference(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Mean and Ledoit-Wolf precision of the reference embeddings."""
    from sklearn.covariance import LedoitWolf
    x = np.asarray(x, dtype=np.float64)
    mu = x.mean(axis=0)
    return mu, LedoitWolf(assume_centered=True).fit(x - mu).precision_


def distance(x: np.ndarray, ref: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    mu, prec = ref
    d = np.asarray(x, dtype=np.float64) - mu
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, prec, d), 0.0))


def site_medians(d: np.ndarray, n: int, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Median distance of n photos drawn without replacement, ``draws`` times."""
    d = np.asarray(d, dtype=float)
    if len(d) < n:
        return np.array([])
    return np.array([np.median(d[rng.choice(len(d), n, replace=False)]) for _ in range(draws)])


def auroc(neg: np.ndarray, pos: np.ndarray) -> float:
    from scipy.stats import mannwhitneyu
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    return float(mannwhitneyu(pos, neg, alternative="two-sided").statistic / (len(pos) * len(neg)))


def judge_fold(ref_x: np.ndarray, val: Dict[str, np.ndarray], test: Dict[str, np.ndarray],
               rng: np.random.Generator) -> List[dict]:
    """One fold: fit on ``ref_x``, thresholds on the validation embeddings ``val`` (camera ->
    array), flag rates on every test set (name -> array)."""
    ref = fit_reference(ref_x)
    dval = {k: distance(v, ref) for k, v in val.items()}
    tau = float(np.quantile(np.concatenate(list(dval.values())), Q))
    tau_site = {n: float(np.quantile(np.concatenate([site_medians(v, n, SITE_DRAWS // len(dval), rng)
                                                     for v in dval.values()]), Q)) for n in SITE_N}
    dtest = {k: distance(v, ref) for k, v in test.items()}
    fam = np.concatenate([dtest[k] for k in FAMILIAR if k in dtest])
    rows = []
    for k, d in dtest.items():
        r = {"set": k, "photos": int(len(d)), "familiar": k in FAMILIAR, "median_distance": float(np.median(d)),
             "photo_flagged": float((d > tau).mean()),
             "photo_auroc_vs_familiar": auroc(fam, d) if k not in FAMILIAR else float("nan")}
        for n in SITE_N:
            m = site_medians(d, n, SITE_DRAWS, rng)
            r[f"site{n}_flagged"] = float((m > tau_site[n]).mean()) if len(m) else float("nan")
        rows.append(r)
    return rows


def roles(files: Sequence[str], split_csv: str) -> np.ndarray:
    """Each file's split (train/val/test) in ``split_csv``; '' if not listed."""
    sf = pd.read_csv(split_csv)
    m = dict(zip(sf["file"].astype(str), sf["split"].astype(str)))
    return np.array([m.get(str(f), "") for f in files])


def load_set(emb: str, name: str, run: str) -> Tuple[pd.DataFrame, np.ndarray]:
    t = pd.read_csv(os.path.join(emb, f"{name}.csv"), dtype={"file": str})
    x = np.load(os.path.join(emb, f"{name}__{run}.npy")).astype(np.float64)
    if len(t) != len(x):
        raise SystemExit(f"[fatal] {name} {run}: {len(t)} rows against {len(x)} embeddings")
    return t, x


def cmd_analyze(a) -> int:
    rng = np.random.default_rng(SEED)
    runs = sorted({os.path.basename(p).split("__", 1)[1][:-4] for p in glob.glob(os.path.join(a.emb, "phone__*.npy"))})
    if not runs:
        raise SystemExit(f"[fatal] no phone__<run>.npy in {a.emb}")
    rows = []
    for run in runs:
        k = run.split("_")[0][len("fold"):]
        ph, xph = load_set(a.emb, "phone", run)
        cn, xcn = load_set(a.emb, "canon", run)
        rp = roles(ph["file"], os.path.join(a.runs, f"fold{k}", "seed0", "split_handheld.csv"))
        rc = roles(cn["file"], os.path.join(a.runs, f"fold{k}", "seed0", "split_tabletop.csv"))
        ref_x = np.concatenate([xph[rp == "train"], xcn[rc == "train"]])
        val = {"phone": xph[rp == "val"], "canon": xcn[rc == "val"]}
        test = {"phone_test": xph[rp == "test"], "canon_test": xcn[rc == "test"]}
        for name in UNFAMILIAR:
            test[name] = load_set(a.emb, name, run)[1]
        print(f"[info] {run}: reference {len(ref_x)} photos (phone {int((rp == 'train').sum())}, "
              f"Canon {int((rc == 'train').sum())}); validation {len(val['phone'])} + {len(val['canon'])}", flush=True)
        for r in judge_fold(ref_x, val, test, rng):
            rows.append({"run": run, **r})
    res = pd.DataFrame(rows)
    os.makedirs(a.out, exist_ok=True)
    res.to_csv(os.path.join(a.out, "novelty_runs.csv"), index=False)
    cols = ["photos", "median_distance", "photo_flagged", "photo_auroc_vs_familiar"] + [f"site{n}_flagged" for n in SITE_N]
    order = {k: i for i, k in enumerate(FAMILIAR + UNFAMILIAR)}
    g = res.groupby("set")[cols]
    sm = g.mean().join(g.min()[["photo_flagged"] + [f"site{n}_flagged" for n in SITE_N]], rsuffix="_min")
    sm = sm.reset_index().assign(_o=lambda f: f["set"].map(order)).sort_values("_o").drop(columns="_o")
    sm.to_csv(os.path.join(a.out, "novelty.csv"), index=False)
    txt = (f"CAMERA NOVELTY (Mahalanobis distance to each fold's training photos, seed-0 nets; flag above the "
           f"{Q:.0%} point of its validation photos / sites; mean over {len(runs)} folds, _min = lowest fold)\n"
           + sm.round(3).to_string(index=False))
    print(txt)
    with open(os.path.join(a.out, "novelty.txt"), "w") as f:
        f.write(txt + "\n")
    return 0


# --------------------------------------------------------------------------- #
# embed (GPU)
# --------------------------------------------------------------------------- #
def embed_frame(nets, df: pd.DataFrame, img_dir: str, size: int, targets: List[str], dev,
                batch_size: int = 64, num_workers: int = 8) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """Every net's trunk embedding of every photo of ``df`` (one decode per photo), through the
    trainers' evaluation path (``MultiTargetDataset`` in val mode), as ``camera_atlas.score_frame``."""
    import torch
    from torch.utils.data import DataLoader
    from fundus_utils import seed_worker
    from train_retinareach import MultiTargetDataset
    ds = MultiTargetDataset(df, img_dir, targets, "val", size)
    if len(ds) < len(df):
        print(f"[warn] {len(df) - len(ds)} listed photos are not on disk and are skipped")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                    worker_init_fn=seed_worker, pin_memory=dev.type == "cuda")
    outs: Dict[str, list] = {name: [] for name, _ in nets}
    with torch.no_grad():
        for i, b in enumerate(dl):
            x = b["image"].to(dev, non_blocking=dev.type == "cuda")
            for name, net in nets:
                outs[name].append(net.embed(x).float().cpu())
            if i % 20 == 0:
                print(f"  batch {i}/{len(dl)}", flush=True)
    return ds.df.reset_index(drop=True), {n: torch.cat(v).numpy() for n, v in outs.items()}


def tables(a, rng: np.random.Generator) -> Dict[str, Tuple[pd.DataFrame, str]]:
    from brset_dataset import load_any
    from camera_atlas import table_for
    from metadata_model import load_table
    for r in (a.mbrset_root, a.brset_root, a.ddr_root, a.aptos_root):
        if "messidor" in str(r).lower():
            raise SystemExit("[fatal] Messidor-2 is the once-only external test (REPORT 10.20)")
    out = {"phone": (load_table(a.mbrset_root, "mbrset")[0], load_any(a.mbrset_root, "mbrset")["images_dir"])}
    src = load_any(a.brset_root, "brset")
    canon = src["df"][src["df"]["camera"].astype(str).str.contains("Canon", case=False)].reset_index(drop=True)
    r = roles(canon["file"], os.path.join(a.runs, "fold0", "seed0", "split_tabletop.csv"))
    train = np.flatnonzero(r == "train")
    keep = np.sort(np.r_[np.flatnonzero((r == "val") | (r == "test")),
                         rng.choice(train, min(N_CANON_TRAIN, len(train)), replace=False)])
    out["canon"] = (canon.iloc[keep].reset_index(drop=True), src["images_dir"])
    out["brset_nikon"] = table_for("brset_nikon", a.brset_root)
    for name, root in (("ddr", a.ddr_root), ("aptos", a.aptos_root)):
        df, img = table_for(name, root)
        out[name] = (df.iloc[np.sort(rng.choice(len(df), min(N_UNSEEN, len(df)), replace=False))].reset_index(drop=True), img)
    return out


def cmd_embed(a) -> int:
    import torch
    from camera_atlas import load_nets
    from fundus_utils import seed_everything
    from train_mbrset import pick_device
    seed_everything(0, deterministic=True)
    dev = pick_device() if a.device == "auto" else torch.device(a.device)
    paths = sorted(glob.glob(a.checkpoints))
    if not paths:
        raise SystemExit(f"[fatal] no checkpoints match {a.checkpoints!r}")
    nets, size, targets = load_nets(paths, dev)
    print(f"[info] {len(nets)} nets ({', '.join(n for n, _ in nets)}), {size} px, device {dev}", flush=True)
    os.makedirs(a.out, exist_ok=True)
    for name, (df, img) in tables(a, np.random.default_rng(SEED)).items():
        print(f"[info] {name}: {len(df)} photos", flush=True)
        t, emb = embed_frame(nets, df, img, size, targets, dev, a.batch_size, a.num_workers)
        t[["file"]].to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
        for run, x in emb.items():
            np.save(os.path.join(a.out, f"{name}__{run}.npy"), x.astype(np.float16))
    print(f"[done] embeddings in {a.out}")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Can the device tell it is on an unfamiliar camera?")
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("embed")
    e.add_argument("--checkpoints", default="ck_cv_mixed/fold*/seed0.pt")
    e.add_argument("--runs", default="exp_cv_mixed")
    e.add_argument("--mbrset-root", required=True)
    e.add_argument("--brset-root", required=True)
    e.add_argument("--ddr-root", required=True)
    e.add_argument("--aptos-root", required=True)
    e.add_argument("--batch-size", type=int, default=64)
    e.add_argument("--num-workers", type=int, default=8)
    e.add_argument("--device", default="auto")
    e.add_argument("--out", default="exp_novelty")
    z = sub.add_parser("analyze")
    z.add_argument("--emb", default="exp_novelty")
    z.add_argument("--runs", default="exp_cv_mixed")
    z.add_argument("--out", default="exp_novelty")
    a = ap.parse_args(argv)
    return {"embed": cmd_embed, "analyze": cmd_analyze}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
