"""
automorph_disc_rimfix.py
========================
Amendment 1 to ``vessel_prereg.json`` (``vessel_prereg_amendment1.md``): erase
rim blobs from AutoMorph's disc/cup mask, then rerun AutoMorph's own disc and
zone step on the cleaned masks.

AutoMorph's disc model also marks bright crescents on the rim of the circular
field of view. Its validity check in ``optic_disc_centre``
(``M2_lwnet_disc_cup/generate_av_results.py``) counts every blob, so a rim
crescent stretches the disc box across the image and the photo gets no zone B
or C (no CRAE / CRVE). On BRSET Canon that was 7,589 of 10,074 photos.

``run`` builds a new AutoMorph data folder ``--out`` from ``--data``:

1. every disc/cup mask (``Results/M2/optic_disc_cup/resized/*.png``) is read; in
   the disc channel (red) and the cup channel (blue), each connected blob
   (8-connectivity) whose centroid lies more than ``--rim`` x the mask width
   from the mask centre is erased. A changed mask is written to ``--out``; an
   unchanged one is a symlink to the original. ``rimfix_masks.csv`` lists what
   was erased;
2. ``--out`` links to everything else ``--data`` has (images, name_map, M0, M1,
   the M2 vessel maps), so nothing is copied and ``--data`` is only read;
3. AutoMorph's ``optic_disc_centre`` (imported, unmodified) runs on shards of
   the photos, ``--jobs`` at a time, each shard with its own outputs;
4. the shards' zone images are moved into ``--out`` and their
   ``Disc_cup_results.csv`` rows stacked.

Then ``automorph_m3_parallel.py --data <out> --out <out>`` measures M3.

``verify`` is the amendment's check 1: for every photo where nothing was
erased, the zone images must be byte-identical to AutoMorph's own in
``--data`` and the disc/cup rows identical.

    python automorph_disc_rimfix.py run --data automorph/brset_canon --out automorph_rimfix/brset_canon \\
        --work automorph_rimfix/work_brset --automorph /data/users4/dongye/AutoMorph \\
        --python /data/users4/dongye/envs/automorph/bin/python --shards 32
    python automorph_disc_rimfix.py verify --data automorph/brset_canon --out automorph_rimfix/brset_canon
"""
from __future__ import annotations

import argparse
import csv
import filecmp
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from automorph_m3_parallel import read_rows, stack, write_rows  # noqa: E402

RIM = 0.40
MASKS = os.path.join("Results", "M2", "optic_disc_cup", "resized")
CENTRINGS = ("Disc_centred", "Macular_centred")
# inputs optic_disc_centre reads, per vessel folder; every other entry it writes ('*centred*')
INPUTS = {"binary_vessel": ("binary_process", "binary_skeleton"),
          "artery_vein": ("artery_binary_process", "vein_binary_process",
                          "artery_binary_skeleton", "vein_binary_skeleton")}
CALL = ("import os, generate_av_results as g; D = os.environ['AUTOMORPH_DATA']; "
        "g.optic_disc_centre(D + '/Results/M2/optic_disc_cup/resized/', "
        "D + '/Results/M2/binary_vessel/', D + '/Results/M2/artery_vein/')")


def clean_mask(m: np.ndarray, rim: float = RIM):
    """Erase blobs of channels 0 (cup) and 2 (disc) centred beyond rim x width
    from the centre. Returns (mask, stats); the input is not modified."""
    from skimage import measure
    out = m.copy()
    h, w = m.shape[:2]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    stats = {}
    for ch, name in ((2, "disc"), (0, "cup")):
        lab = measure.label(m[..., ch] > 0, connectivity=2)
        regs = measure.regionprops(lab)
        gone = [r for r in regs if np.hypot(r.centroid[0] - cy, r.centroid[1] - cx) > rim * w]
        for r in gone:
            out[..., ch][lab == r.label] = 0
        stats.update({f"{name}_blobs": len(regs), f"{name}_erased": len(gone),
                      f"{name}_erased_px": int(sum(r.area for r in gone))})
    return out, stats


def _clean_one(args):
    src, dst, rim = args
    import cv2
    m = cv2.imread(src)
    if m is None:
        raise SystemExit(f"[fatal] cannot read mask {src}")
    c, st = clean_mask(m, rim)
    if st["disc_erased"] or st["cup_erased"]:
        if not cv2.imwrite(dst, c):
            raise SystemExit(f"[fatal] cannot write {dst}")
    else:
        os.symlink(src, dst)
    return os.path.basename(src), st


def link_tree(data: str, out: str) -> None:
    """``out`` mirrors ``data`` by symlinks, except the folders this step rewrites."""
    os.makedirs(out)
    for n in os.listdir(data):
        if n == "Results":
            continue
        s = os.path.join(data, n)
        if os.path.isfile(s) and n.endswith(".csv"):
            with open(s, "rb") as f, open(os.path.join(out, n), "wb") as g:
                g.write(f.read())
        else:
            os.symlink(s, os.path.join(out, n))
    R, Ro = os.path.join(data, "Results"), os.path.join(out, "Results")
    for m in ("M0", "M1"):
        os.makedirs(Ro, exist_ok=True)
        os.symlink(os.path.join(R, m), os.path.join(Ro, m))
    for sub in ("binary_vessel", "artery_vein", "optic_disc_cup"):
        os.makedirs(os.path.join(Ro, "M2", sub))
        for n in sorted(os.listdir(os.path.join(R, "M2", sub))):
            if "centred" in n or (sub == "optic_disc_cup" and n == "resized"):
                continue
            os.symlink(os.path.join(R, "M2", sub, n), os.path.join(Ro, "M2", sub, n))
    os.makedirs(os.path.join(Ro, "M2", "optic_disc_cup", "resized"))
    os.makedirs(os.path.join(Ro, "M3"))


def build_shard(data: str, out: str, root: str, names: list[str]) -> None:
    R = os.path.join(root, "Results")
    os.makedirs(R)
    os.symlink(os.path.join(data, "Results", "M0"), os.path.join(R, "M0"))
    os.makedirs(os.path.join(root, MASKS))
    for n in names:
        os.symlink(os.path.join(out, MASKS, n), os.path.join(root, MASKS, n))
    for sub, dirs in INPUTS.items():
        os.makedirs(os.path.join(R, "M2", sub), exist_ok=True)
        for d in dirs:
            os.symlink(os.path.join(data, "Results", "M2", sub, d), os.path.join(R, "M2", sub, d))
    os.makedirs(os.path.join(R, "M3"))


def run_shard(py: str, automorph: str, root: str, log: str) -> tuple[int, float]:
    t0 = time.time()
    env = dict(os.environ, AUTOMORPH_DATA=root, PYTHONUNBUFFERED="1", CUDA_VISIBLE_DEVICES="")
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(v, "1")
    with open(log, "w") as f:
        rc = subprocess.run([py, "-c", CALL], cwd=os.path.join(automorph, "M2_lwnet_disc_cup"), env=env,
                            stdout=f, stderr=subprocess.STDOUT).returncode
    return rc, time.time() - t0


def cmd_run(a) -> int:
    data, out, work = (os.path.abspath(p) for p in (a.data, a.out, a.work))
    for p, what in ((out, "--out"), (work, "--work")):
        if "M2" in p:
            raise SystemExit(f"[fatal] {what} must not contain 'M2' (AutoMorph splits paths there): {p}")
        if os.path.exists(p):
            raise SystemExit(f"[fatal] {what} {p} exists; give a new folder")
    for p in (os.path.join(data, MASKS), os.path.join(data, "Results", "M0", "crop_info.csv"),
              *(os.path.join(data, "Results", "M2", s, d) for s, ds in INPUTS.items() for d in ds)):
        if not os.path.exists(p):
            raise SystemExit(f"[fatal] missing {p}: has AutoMorph's M2 finished for {data}?")
    names = sorted(n for n in os.listdir(os.path.join(data, MASKS)) if n.endswith(".png"))
    if a.limit:
        names = names[: a.limit]
    t0 = time.time()

    link_tree(data, out)
    tasks = [(os.path.join(data, MASKS, n), os.path.join(out, MASKS, n), a.rim) for n in names]
    rows = []
    with ProcessPoolExecutor(max_workers=a.jobs or a.shards) as pool:
        for name, st in pool.map(_clean_one, tasks, chunksize=64):
            rows.append([name] + [st[k] for k in ("disc_blobs", "disc_erased", "disc_erased_px",
                                                  "cup_blobs", "cup_erased", "cup_erased_px")])
    write_rows(os.path.join(out, "rimfix_masks.csv"),
               ["Name", "disc_blobs", "disc_erased", "disc_erased_px", "cup_blobs", "cup_erased", "cup_erased_px"],
               rows)
    changed = sum(1 for r in rows if r[2] or r[5])
    print(f"[clean] {len(names)} masks, rim {a.rim}: {changed} changed "
          f"({sum(1 for r in rows if r[2])} lost a disc blob, {sum(1 for r in rows if r[5])} a cup blob)", flush=True)

    roots = []
    for k in range(a.shards):
        mine = names[k:: a.shards]
        root = os.path.join(work, "shards", f"s{k:02d}")
        build_shard(data, out, root, mine)
        roots.append((root, len(mine)))
    os.makedirs(os.path.join(work, "logs"))
    failed = []
    with ThreadPoolExecutor(max_workers=a.jobs or a.shards) as pool:
        futs = {pool.submit(run_shard, a.python, a.automorph, r,
                            os.path.join(work, "logs", f"s{k:02d}.log")): k for k, (r, _) in enumerate(roots)}
        for i, fut in enumerate(as_completed(futs), 1):
            k = futs[fut]
            rc, dt = fut.result()
            r, n = roots[k]
            got = 0
            for c in CENTRINGS:
                p = os.path.join(r, "Results", "M3", c, "Disc_cup_results.csv")
                if os.path.isfile(p):
                    got += len(read_rows(p)[1])
            ok = rc == 0 and got == n
            if not ok:
                failed.append(f"shard {k} (exit {rc}, {got} of {n} photos placed)")
            print(f"[{i}/{len(roots)}] shard {k}: {'ok' if ok else 'FAILED'} in {dt / 60:.1f} min", flush=True)
    if failed:
        print("[fatal] " + "; ".join(failed) + f". Logs in {work}/logs", flush=True)
        return 1

    moved = 0
    for r, _ in roots:
        for sub in INPUTS:
            base = os.path.join(r, "Results", "M2", sub)
            for d in sorted(os.listdir(base)):
                src = os.path.join(base, d)
                if os.path.islink(src) or not os.path.isdir(src):
                    continue
                dst = os.path.join(out, "Results", "M2", sub, d)
                os.makedirs(dst, exist_ok=True)
                for f in os.listdir(src):
                    if os.path.exists(os.path.join(dst, f)):
                        raise SystemExit(f"[fatal] {sub}/{d}/{f} came from two shards")
                    os.replace(os.path.join(src, f), os.path.join(dst, f))
                    moved += 1
    for c in CENTRINGS:
        parts = [os.path.join(r, "Results", "M3", c, "Disc_cup_results.csv") for r, _ in roots]
        dest = os.path.join(out, "Results", "M3", c, "Disc_cup_results.csv")
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        n = stack(parts, dest)
        h, body = read_rows(dest)
        body.sort(key=lambda row: row[0])  # AutoMorph's own order (sorted names): one process, same file
        write_rows(dest, h, body)
        valid = sum(1 for row in body if float(row[h.index("Disc_height")]) != -1)
        print(f"[merge] {c}: {n} photos, {valid} with a valid disc (zone B/C made)", flush=True)
    print(f"[done] {moved} zone images in {out}/Results/M2; {(time.time() - t0) / 60:.1f} min")
    return 0


def cmd_verify(a) -> int:
    """Check 1: photos where nothing was erased reproduce AutoMorph's own files exactly."""
    data, out = os.path.abspath(a.data), os.path.abspath(a.out)
    h, rows = read_rows(os.path.join(out, "rimfix_masks.csv"))
    untouched = {r[0] for r in rows if r[h.index("disc_erased")] == "0" and r[h.index("cup_erased")] == "0"}
    bad, checked = [], 0
    for sub in INPUTS:
        for d in sorted(os.listdir(os.path.join(data, "Results", "M2", sub))):
            if "centred" not in d:
                continue
            A, B = os.path.join(data, "Results", "M2", sub, d), os.path.join(out, "Results", "M2", sub, d)
            a_names = {n for n in os.listdir(A) if n in untouched}
            b_names = {n for n in os.listdir(B) if n in untouched} if os.path.isdir(B) else set()
            if a_names != b_names:
                bad.append(f"{sub}/{d}: {len(a_names ^ b_names)} untouched photos in one folder only")
            for n in sorted(a_names & b_names):
                checked += 1
                if not filecmp.cmp(os.path.join(A, n), os.path.join(B, n), shallow=False):
                    bad.append(f"{sub}/{d}/{n} differs")
    for c in CENTRINGS:
        src = os.path.join(a.disc_cup_dir or os.path.join(data, "Results", "M3"), c, "Disc_cup_results.csv")
        ha, ra = read_rows(src)
        hb, rb = read_rows(os.path.join(out, "Results", "M3", c, "Disc_cup_results.csv"))
        if ha != hb:
            bad.append(f"{c} Disc_cup_results.csv header differs")
        A = {r[0]: r for r in ra if r[0] in untouched}
        B = {r[0]: r for r in rb if r[0] in untouched}
        if A != B:
            bad.append(f"{c} Disc_cup_results.csv: {sum(1 for k in A.keys() | B.keys() if A.get(k) != B.get(k))} "
                       f"untouched rows differ")
    print(f"[verify] {len(untouched)} untouched photos; {checked} zone images compared byte for byte")
    for b in bad[:20]:
        print("  FAIL " + b)
    print("[verify] PASS" if not bad else f"[verify] FAIL ({len(bad)} problems)")
    return 0 if not bad else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    r = sp.add_parser("run")
    r.add_argument("--data", required=True, help="AutoMorph data folder whose M0-M2 are done (only read)")
    r.add_argument("--out", required=True, help="new AutoMorph data folder for the amended outputs")
    r.add_argument("--work", required=True, help="new folder for shards and logs")
    r.add_argument("--automorph", required=True, help="the AutoMorph clone (code is only read)")
    r.add_argument("--python", default=sys.executable, help="the AutoMorph env's python")
    r.add_argument("--rim", type=float, default=RIM)
    r.add_argument("--shards", type=int, default=16)
    r.add_argument("--jobs", type=int, default=None)
    r.add_argument("--limit", type=int, default=0, help="first N photos only (testing)")
    v = sp.add_parser("verify")
    v.add_argument("--data", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--disc-cup-dir", help="where --data's Disc_cup_results.csv files are, if AutoMorph's "
                                          "csv_merge.py has already removed them from Results/M3")
    a = ap.parse_args(argv)
    return cmd_run(a) if a.cmd == "run" else cmd_verify(a)


if __name__ == "__main__":
    sys.exit(main())
