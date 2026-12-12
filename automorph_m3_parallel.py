"""
automorph_m3_parallel.py
========================
Run AutoMorph's M3 feature step (github.com/rmaphoh/AutoMorph) on many CPUs.

AutoMorph's ``run.sh`` runs its six M3 scripts one after another, each a single
process over every gradable photo. On mBRSET that took about 14 s a photo for
the four zone scripts alone, so BRSET's ~10,000 Canon photos need roughly two
days of M3 after segmentation, longer than a GPU job's time limit allows.

Every M3 script measures each photo on its own. Each one reads its own
skeleton and vessel-map folders (``Results/M2/<artery_vein|binary_vessel>/
<prefix>_<kind>_skeleton`` and ``..._process``, both written by M2; M3 only reads
them), ``Results/M3/<centring>/Disc_cup_results.csv`` and
``Results/M0/crop_info.csv``, and writes one CSV. A photo whose files are
missing is caught by AutoMorph's bare ``except`` and written as -1, so a shard
missing its inputs fails silently: check a run against AutoMorph's own output.
This script therefore:

1. splits each centring's photos into ``--shards`` shards (round robin over the
   sorted names);
2. builds every shard as its own small ``Results/`` tree under ``--work``:
   symlinks to that shard's skeleton and ``_process`` PNGs, the shard's rows of
   ``Disc_cup_results.csv`` and a link to ``crop_info.csv``;
3. runs every (script, shard) pair as its own process, ``--jobs`` at a time,
   with ``AUTOMORPH_DATA`` pointing at the shard;
4. stacks each script's CSV across shards (text lines, unchanged) into
   ``<work>/step_csvs/`` and ``<out>/Results/M3/<centring>/``;
5. unless ``--no-merge``, runs AutoMorph's own ``csv_merge.py`` on ``--out``,
   which writes ``Disc_Features.csv`` and ``Macular_Features.csv`` and, as in
   ``run.sh``, removes the per-step folders (copies stay in ``step_csvs``).

Checked on mBRSET (2,512 gradable photos, 16 shards, 1.7 h against AutoMorph's
own 8.9 h of M3): every step's CSV and both merged files matched AutoMorph's own
output (same photos, same 73 columns, largest difference 1.8e-15, identical
missing values; box job 5216294 against job 5213737).

AutoMorph's code and the dataset's ``Results/M0-M2`` are only read. The shard
path must not contain "M2": AutoMorph finds ``crop_info.csv`` by splitting the
store path at its first "M2".

    python automorph_m3_parallel.py --data automorph/brset_canon \\
        --automorph /data/users4/dongye/AutoMorph --work automorph/brset_canon_m3par \\
        --out automorph/brset_canon --shards 12 --jobs 12 --python /data/users4/dongye/envs/automorph/bin/python
"""
from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

# (key, folder, script, centring, prefix, output csv), most expensive first
STEPS = (
    ("macular_C", "M3_feature_zone/retipy", "create_datasets_macular_centred_C.py",
     "Macular_centred", "macular_Zone_C_centred", "Macular_Zone_C_Measurement.csv"),
    ("macular_whole", "M3_feature_whole_pic/retipy", "create_datasets_macular_centred.py",
     "Macular_centred", "macular_centred", "Macular_Measurement.csv"),
    ("macular_B", "M3_feature_zone/retipy", "create_datasets_macular_centred_B.py",
     "Macular_centred", "macular_Zone_B_centred", "Macular_Zone_B_Measurement.csv"),
    ("disc_C", "M3_feature_zone/retipy", "create_datasets_disc_centred_C.py",
     "Disc_centred", "Zone_C_disc_centred", "Disc_Zone_C_Measurement.csv"),
    ("disc_whole", "M3_feature_whole_pic/retipy", "create_datasets_disc_centred.py",
     "Disc_centred", "disc_centred", "Disc_Measurement.csv"),
    ("disc_B", "M3_feature_zone/retipy", "create_datasets_disc_centred_B.py",
     "Disc_centred", "Zone_B_disc_centred", "Disc_Zone_B_Measurement.csv"),
)
KINDS = (("artery_vein", "artery"), ("artery_vein", "vein"), ("binary_vessel", "binary"))
CENTRINGS = ("Disc_centred", "Macular_centred")


def skeleton_dir(results: str, prefix: str, sub: str, kind: str) -> str:
    return os.path.join(results, "M2", sub, f"{prefix}_{kind}_skeleton")


def read_rows(path: str) -> tuple[list[str], list[list[str]]]:
    with open(path, newline="", encoding="utf8") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise SystemExit(f"[fatal] empty CSV {path}")
    return rows[0], rows[1:]


def write_rows(path: str, header: list[str], rows: list[list[str]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def centring_names(results: str, centring: str, steps) -> list[str]:
    """Every photo name the centring's selected scripts could see: Disc_cup rows
    plus every skeleton PNG of those scripts."""
    header, rows = read_rows(os.path.join(results, "M3", centring, "Disc_cup_results.csv"))
    i = header.index("Name")
    names = {r[i] for r in rows}
    for s in steps:
        if s[3] != centring:
            continue
        for sub, kind in KINDS:
            d = skeleton_dir(results, s[4], sub, kind)
            if os.path.isdir(d):
                names.update(n for n in os.listdir(d) if n.endswith(".png"))
    return sorted(names)


def assign_shards(names: list[str], k: int) -> dict[str, int]:
    return {n: i % k for i, n in enumerate(names)}


def build_shard(results: str, root: str, shard: int, assign: dict[str, dict[str, int]], steps) -> dict:
    """Lay out shard ``shard`` under ``root``; returns photo counts per centring."""
    out = os.path.join(root, "Results")
    os.makedirs(os.path.join(out, "M0"), exist_ok=True)
    os.symlink(os.path.join(results, "M0", "crop_info.csv"), os.path.join(out, "M0", "crop_info.csv"))
    counts = {}
    for c in CENTRINGS:
        if c not in assign:
            continue
        header, rows = read_rows(os.path.join(results, "M3", c, "Disc_cup_results.csv"))
        i = header.index("Name")
        mine = [r for r in rows if assign[c].get(r[i]) == shard]
        write_rows(os.path.join(out, "M3", c, "Disc_cup_results.csv"), header, mine)
        counts[c] = sum(1 for v in assign[c].values() if v == shard)
    for s in steps:
        c, prefix = s[3], s[4]
        for sub, kind in KINDS:
            for suffix in ("skeleton", "process"):
                folder = f"{prefix}_{kind}_{suffix}"
                src = os.path.join(results, "M2", sub, folder)
                dst = os.path.join(out, "M2", sub, folder)
                os.makedirs(dst, exist_ok=True)
                if not os.path.isdir(src):
                    continue
                for n in os.listdir(src):
                    if n.endswith(".png") and assign[c].get(n) == shard:
                        os.symlink(os.path.join(src, n), os.path.join(dst, n))
    return counts


def stack(paths: list[str], dest: str) -> int:
    """Concatenate shard CSVs with identical headers; refuses duplicate names."""
    header, allrows = None, []
    for p in paths:
        h, rows = read_rows(p)
        if header is None:
            header = h
        elif h != header:
            raise SystemExit(f"[fatal] header of {p} differs from {paths[0]}")
        allrows.extend(rows)
    i = header.index("Name")
    names = [r[i] for r in allrows]
    if len(set(names)) != len(names):
        raise SystemExit(f"[fatal] a photo appears in more than one shard of {os.path.basename(dest)}")
    write_rows(dest, header, allrows)
    return len(allrows)


def run_task(py: str, automorph: str, step, root: str, log: str) -> tuple[int, float]:
    t0 = time.time()
    env = dict(os.environ, AUTOMORPH_DATA=root, PYTHONUNBUFFERED="1")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(v, "1")  # one process per CPU; no hidden math-library threads
    with open(log, "w") as f:
        rc = subprocess.run([py, step[2]], cwd=os.path.join(automorph, step[1]), env=env,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    return rc, time.time() - t0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data", required=True, help="the AUTOMORPH_DATA folder whose M0-M2 are done")
    ap.add_argument("--automorph", required=True, help="the AutoMorph clone (code is only read)")
    ap.add_argument("--work", required=True, help="new folder for shards, logs and stacked CSVs")
    ap.add_argument("--out", required=True,
                    help="where the stacked CSVs and csv_merge output go: --data itself for a real run, "
                         "another folder for a check (required, so a test never writes into --data)")
    ap.add_argument("--shards", type=int, default=12)
    ap.add_argument("--jobs", type=int, default=None, help="processes at a time (default --shards)")
    ap.add_argument("--python", default=sys.executable, help="the AutoMorph env's python")
    ap.add_argument("--steps", default=",".join(s[0] for s in STEPS),
                    help="comma list of " + ", ".join(s[0] for s in STEPS))
    ap.add_argument("--limit", type=int, default=0, help="first N photos per centring (testing)")
    ap.add_argument("--no-merge", action="store_true", help="stop after stacking; skip csv_merge.py")
    a = ap.parse_args(argv)

    data, work = os.path.abspath(a.data), os.path.abspath(a.work)
    out = os.path.abspath(a.out)
    results = os.path.join(data, "Results")
    keys = [k for k in a.steps.split(",") if k]
    steps = [s for s in STEPS if s[0] in keys]
    unknown = set(keys) - {s[0] for s in STEPS}
    if unknown:
        raise SystemExit(f"[fatal] unknown steps {sorted(unknown)}")
    if "M2" in work:
        raise SystemExit(f"[fatal] --work must not contain 'M2' (AutoMorph splits paths there): {work}")
    if os.path.exists(work):
        raise SystemExit(f"[fatal] --work {work} exists; give a new folder")
    if not a.no_merge and len(steps) != len(STEPS):
        raise SystemExit("[fatal] csv_merge.py needs all six steps; add --no-merge for a subset")
    done_already = [f for f in ("Disc_Features.csv", "Macular_Features.csv")
                    if os.path.exists(os.path.join(out, "Results", "M3", f))]
    if done_already:
        raise SystemExit(f"[fatal] {out}/Results/M3 already has {done_already}; AutoMorph's M3 finished there")
    for p in (os.path.join(results, "M0", "crop_info.csv"),
              *(os.path.join(results, "M3", c, "Disc_cup_results.csv") for c in {s[3] for s in steps})):
        if not os.path.isfile(p):
            raise SystemExit(f"[fatal] missing {p}: has M2 finished for {data}?")

    assign = {}
    for c in sorted({s[3] for s in steps}):
        names = centring_names(results, c, steps)
        if a.limit:
            names = names[: a.limit]
        assign[c] = assign_shards(names, a.shards)
        print(f"[info] {c}: {len(names)} photos over {a.shards} shards", flush=True)

    os.makedirs(os.path.join(work, "logs"))
    roots = []
    for k in range(a.shards):
        root = os.path.join(work, "shards", f"s{k:02d}")
        build_shard(results, root, k, assign, steps)
        roots.append(root)
    print(f"[info] built {a.shards} shards under {work}/shards", flush=True)

    tasks = [(s, k) for s in steps for k in range(a.shards)]
    jobs = a.jobs or a.shards
    t0 = time.time()
    failed = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futs = {pool.submit(run_task, a.python, a.automorph, s, roots[k],
                            os.path.join(work, "logs", f"{s[0]}_s{k:02d}.log")): (s, k) for s, k in tasks}
        done = 0
        for fut in as_completed(futs):
            s, k = futs[fut]
            rc, dt = fut.result()
            done += 1
            csv_path = os.path.join(roots[k], "Results", "M3", s[3], s[5])
            ok = rc == 0 and os.path.isfile(csv_path)
            if not ok:
                failed.append(f"{s[0]} shard {k} (exit {rc})")
            print(f"[{done}/{len(tasks)}] {s[0]} shard {k}: {'ok' if ok else 'FAILED'} in {dt / 60:.1f} min "
                  f"({(time.time() - t0) / 3600:.2f} h elapsed)", flush=True)
    if failed:
        print("[fatal] failed: " + "; ".join(failed) + f". Logs in {work}/logs", flush=True)
        return 1

    for s in steps:
        paths = [os.path.join(r, "Results", "M3", s[3], s[5]) for r in roots]
        stacked = os.path.join(work, "step_csvs", s[3], s[5])
        n = stack(paths, stacked)
        os.makedirs(os.path.join(out, "Results", "M3", s[3]), exist_ok=True)
        shutil.copy2(stacked, os.path.join(out, "Results", "M3", s[3], s[5]))
        print(f"[stack] {s[3]}/{s[5]}: {n} rows", flush=True)

    if a.no_merge:
        print(f"[done] stacked CSVs in {work}/step_csvs and {out}/Results/M3 (csv_merge skipped)")
        return 0
    env = dict(os.environ, AUTOMORPH_DATA=out)
    rc = subprocess.run([a.python, "csv_merge.py"], cwd=a.automorph, env=env).returncode
    feats = [os.path.join(out, "Results", "M3", f) for f in ("Disc_Features.csv", "Macular_Features.csv")]
    if rc != 0 or not all(os.path.isfile(f) for f in feats):
        print(f"[fatal] csv_merge.py failed (exit {rc}); stacked CSVs are in {work}/step_csvs")
        return 1
    print(f"[done] {feats[0]} and {feats[1]} in {(time.time() - t0) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
