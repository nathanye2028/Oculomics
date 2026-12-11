"""automorph_m3_parallel.py: shards must give the same rows as one process."""
import csv
import os
import sys
import textwrap

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import automorph_m3_parallel as m3  # noqa: E402

FAKE_STEP = textwrap.dedent('''
    import csv, glob, os
    D = os.getenv("AUTOMORPH_DATA")
    CENTRING, PREFIX, OUT = {centring!r}, {prefix!r}, {out!r}
    # like retina.py: crop_info.csv is found by splitting the store path at "M2"
    store = f"{{D}}/Results/M2/binary_vessel/{{PREFIX}}_binary_process"
    assert os.path.isfile(store.split("M2")[0] + "M0/crop_info.csv")
    assert os.path.isdir(store)
    seen = {{}}
    for kind, sub in (("binary", "binary_vessel"), ("artery", "artery_vein"), ("vein", "artery_vein")):
        for p in sorted(glob.glob(f"{{D}}/Results/M2/{{sub}}/{{PREFIX}}_{{kind}}_skeleton/*.png")):
            n = os.path.basename(p)
            proc = f"{{D}}/Results/M2/{{sub}}/{{PREFIX}}_{{kind}}_process/{{n}}"
            if not os.path.isfile(proc):   # AutoMorph: bare except -> -1
                seen.setdefault(n, -1); continue
            seen[n] = seen.get(n, 0) + len(open(p).read()) + len(open(proc).read())
    rows = list(csv.reader(open(f"{{D}}/Results/M3/{{CENTRING}}/Disc_cup_results.csv")))
    disc = {{r[0]: r[1] for r in rows[1:]}}
    with open(f"{{D}}/Results/M3/{{CENTRING}}/{{OUT}}", "w") as f:
        f.write("Name,Disc_height,feat\\n")
        for n in sorted(set(seen) | set(disc)):   # outer join, as AutoMorph does
            f.write(f"{{n}},{{disc.get(n, '')}},{{seen.get(n, -1) * 0.1}}\\n")
''')

FAKE_MERGE = textwrap.dedent('''
    import os, shutil
    D = os.getenv("AUTOMORPH_DATA")
    for c, out in (("Disc_centred", "Disc_Features.csv"), ("Macular_centred", "Macular_Features.csv")):
        parts = sorted(os.listdir(f"{D}/Results/M3/{c}"))
        with open(f"{D}/Results/M3/{out}", "w") as f:
            for p in parts:
                if p.endswith("Measurement.csv"):
                    f.write(open(f"{D}/Results/M3/{c}/{p}").read())
        shutil.rmtree(f"{D}/Results/M3/{c}")
''')


@pytest.fixture
def fake(tmp_path):
    clone = tmp_path / "AutoMorph"
    for key, folder, script, centring, prefix, out in m3.STEPS:
        d = clone / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / script).write_text(FAKE_STEP.format(centring=centring, prefix=prefix, out=out))
    (clone / "csv_merge.py").write_text(FAKE_MERGE)

    data = tmp_path / "data"
    res = data / "Results"
    (res / "M0").mkdir(parents=True)
    (res / "M0" / "crop_info.csv").write_text("Name,Scale_resolution\n")
    photos = {"Disc_centred": [f"d{i:02d}_1.png" for i in range(7)],
              "Macular_centred": [f"m{i:02d}_2.png" for i in range(11)]}
    for c, names in photos.items():
        (res / "M3" / c).mkdir(parents=True)
        with open(res / "M3" / c / "Disc_cup_results.csv", "w") as f:
            f.write("Name,Disc_height\n" + "".join(f"{n},{len(n) * 3.25}\n" for n in names[:-1]))
    for _, _, _, c, prefix, _ in m3.STEPS:
        for sub, kind in m3.KINDS:
            d = m3.skeleton_dir(str(res), prefix, sub, kind)
            os.makedirs(d)
            proc = d.replace("_skeleton", "_process")
            os.makedirs(proc)
            for j, n in enumerate(photos[c]):
                if kind == "vein" and j == 0:
                    continue  # one photo with no vein skeleton
                with open(os.path.join(d, n), "w") as f:
                    f.write(kind * (j + 1))
                with open(os.path.join(proc, n), "w") as f:
                    f.write("p" * (2 * j + 1))
    return clone, data


def rows_of(path):
    with open(path) as f:
        r = list(csv.reader(f))
    return r[0], sorted(r[1:])


def run(clone, data, work, shards, extra=()):
    return m3.main(["--data", str(data), "--automorph", str(clone), "--work", str(work),
                    "--out", str(work) + "_out", "--shards", str(shards), "--jobs", "3",
                    "--python", sys.executable, *extra])


def test_shards_match_one_process(fake, tmp_path):
    clone, data = fake
    assert run(clone, data, tmp_path / "w1", 1, ["--no-merge"]) == 0
    assert run(clone, data, tmp_path / "w3", 3, ["--no-merge"]) == 0
    for _, _, _, c, _, out in m3.STEPS:
        one = rows_of(tmp_path / "w1" / "step_csvs" / c / out)
        three = rows_of(tmp_path / "w3" / "step_csvs" / c / out)
        assert one == three
        n = 7 if c == "Disc_centred" else 11
        assert len(three[1]) == n  # the photo missing from Disc_cup still appears once


def test_shards_read_vessel_maps(fake, tmp_path):
    """No -1 for photos that have every input (the failure that empty _process folders cause)."""
    clone, data = fake
    assert run(clone, data, tmp_path / "w", 3, ["--no-merge"]) == 0
    _, rows = rows_of(tmp_path / "w" / "step_csvs" / "Macular_centred" / "Macular_Zone_B_Measurement.csv")
    assert all(float(r[2]) > 0 for r in rows)


def test_merge_runs_and_keeps_step_copies(fake, tmp_path):
    clone, data = fake
    assert run(clone, data, tmp_path / "w", 4) == 0
    assert (tmp_path / "w_out" / "Results" / "M3" / "Disc_Features.csv").is_file()
    assert (tmp_path / "w_out" / "Results" / "M3" / "Macular_Features.csv").is_file()
    assert not (tmp_path / "w_out" / "Results" / "M3" / "Disc_centred").exists()
    assert (tmp_path / "w" / "step_csvs" / "Disc_centred" / "Disc_Zone_B_Measurement.csv").is_file()
    # the dataset's own Results are untouched
    assert sorted(os.listdir(data / "Results" / "M3" / "Disc_centred")) == ["Disc_cup_results.csv"]


def test_guards(fake, tmp_path):
    clone, data = fake
    with pytest.raises(SystemExit, match="M2"):
        run(clone, data, tmp_path / "M2_work", 2, ["--no-merge"])
    (tmp_path / "exists").mkdir()
    with pytest.raises(SystemExit, match="exists"):
        run(clone, data, tmp_path / "exists", 2, ["--no-merge"])
    with pytest.raises(SystemExit, match="all six"):
        run(clone, data, tmp_path / "sub", 2, ["--steps", "disc_B"])


def test_failed_shard_returns_1(fake, tmp_path):
    clone, data = fake
    bad = clone / "M3_feature_zone" / "retipy" / "create_datasets_disc_centred_B.py"
    bad.write_text("raise SystemExit(3)\n")
    assert run(clone, data, tmp_path / "w", 2, ["--no-merge"]) == 1
    assert (tmp_path / "w" / "logs" / "disc_B_s00.log").is_file()


def test_limit_and_round_robin():
    names = [f"n{i}" for i in range(10)]
    a = m3.assign_shards(names, 3)
    assert [a[n] for n in names] == [0, 1, 2, 0, 1, 2, 0, 1, 2, 0]
