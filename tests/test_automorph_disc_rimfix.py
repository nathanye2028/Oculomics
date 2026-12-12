"""automorph_disc_rimfix.py: rim blobs erased, everything else reproduced exactly."""
import csv
import hashlib
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("skimage")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import automorph_disc_rimfix as rf  # noqa: E402

# A stand-in for AutoMorph's optic_disc_centre with the same file contract: masks in result_path,
# vessel maps under binary_vessel/ and artery_vein/, crop_info.csv found by splitting at "M2",
# zone images for photos whose disc box passes, every blob counted (as AutoMorph does).
FAKE = textwrap.dedent('''
    import os, shutil, cv2, numpy as np
    AUTOMORPH_DATA = os.getenv("AUTOMORPH_DATA", "..")
    def optic_disc_centre(result_path, bv, av):
        assert os.path.isfile(result_path.split("M2")[0] + "M0/crop_info.csv")
        rows = {"Disc_centred": [], "Macular_centred": []}
        for i in sorted(os.listdir(result_path)):
            m = cv2.resize(cv2.imread(result_path + i), (912, 912), interpolation=cv2.INTER_NEAREST)
            dy, dx = np.where(m[..., 2] > 0)
            w, h = dx.max() - dx.min(), dy.max() - dy.min()
            c = "Disc_centred" if abs(dx.mean() - 456) < 60 else "Macular_centred"
            pre = "disc_centred" if c == "Disc_centred" else "macular_centred"
            zb = "Zone_B_disc_centred" if c == "Disc_centred" else "macular_Zone_B_centred"
            for d in (bv + pre + "_binary_skeleton/", av + pre + "_artery_skeleton/", bv + zb + "_binary_skeleton/"):
                os.makedirs(d, exist_ok=True)
            shutil.copy(bv + "binary_skeleton/" + i, bv + pre + "_binary_skeleton/" + i)
            shutil.copy(av + "artery_binary_skeleton/" + i, av + pre + "_artery_skeleton/" + i)
            if w < 912 / 3 and h < 912 / 3:
                z = cv2.imread(bv + "binary_skeleton/" + i)
                z[int(dy.mean()) % 64, int(dx.mean()) % 64] = 255
                cv2.imwrite(bv + zb + "_binary_skeleton/" + i, z)
                rows[c].append(f"{i},{h * 1.25},{w * 1.25}")
            else:
                rows[c].append(f"{i},-1,-1")
        for c, r in rows.items():
            os.makedirs(f"{AUTOMORPH_DATA}/Results/M3/{c}", exist_ok=True)
            with open(f"{AUTOMORPH_DATA}/Results/M3/{c}/Disc_cup_results.csv", "w") as f:
                f.write("Name,Disc_height,Disc_width\\n" + "".join(x + "\\n" for x in r))
''')


def disc_mask(cx, cy, rim=False, cup_rim=False):
    m = np.zeros((512, 512, 3), np.uint8)
    cv2.circle(m, (cx, cy), 22, (0, 0, 255), -1)        # disc (red)
    cv2.circle(m, (cx, cy), 9, (255, 0, 255), -1)       # cup (blue) inside it
    if rim:
        cv2.ellipse(m, (256, 256), (250, 250), 0, -20, 20, (0, 0, 255), 4)   # crescent on the far rim
    if cup_rim:
        cv2.circle(m, (30, 256), 4, (255, 0, 0), -1)
    return m


@pytest.fixture
def fake(tmp_path):
    clone = tmp_path / "AutoMorph"
    (clone / "M2_lwnet_disc_cup").mkdir(parents=True)
    (clone / "M2_lwnet_disc_cup" / "generate_av_results.py").write_text(FAKE)
    data = tmp_path / "data"
    R = data / "Results"
    for d in ("M0", "M1", "M2/optic_disc_cup/resized", "M2/optic_disc_cup/raw",
              *(f"M2/{s}/{x}" for s, xs in rf.INPUTS.items() for x in xs)):
        (R / d).mkdir(parents=True)
    (R / "M0" / "crop_info.csv").write_text("Name,Scale_resolution\n")
    (data / "name_map.csv").write_text("automorph_name,patient\n")
    (data / "images").mkdir()
    photos = {"img01.png": disc_mask(120, 256), "img02.png": disc_mask(130, 250, rim=True),
              "img03.png": disc_mask(256, 256), "img04.png": disc_mask(140, 260, rim=True, cup_rim=True),
              "img05.png": disc_mask(110, 240), "img06.png": disc_mask(125, 270)}
    for i, (n, m) in enumerate(photos.items()):
        cv2.imwrite(str(R / "M2/optic_disc_cup/resized" / n), m)
        for s, xs in rf.INPUTS.items():
            for x in xs:
                v = np.full((64, 64, 3), 10 * i + len(x), np.uint8)
                cv2.imwrite(str(R / "M2" / s / x / n), v)
    # AutoMorph's own run on the original masks
    env = dict(os.environ, AUTOMORPH_DATA=str(data))
    call = rf.CALL
    subprocess.run([sys.executable, "-c", call], cwd=clone / "M2_lwnet_disc_cup", env=env, check=True)
    return clone, data


def tree_digest(root):
    out = {}
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            out[os.path.relpath(p, root)] = hashlib.md5(open(p, "rb").read()).hexdigest()
    return out


def run(clone, data, out, work, shards):
    return rf.main(["run", "--data", str(data), "--out", str(out), "--work", str(work), "--automorph", str(clone),
                    "--python", sys.executable, "--shards", str(shards), "--jobs", "3"])


def rows(path):
    with open(path) as f:
        return sorted(csv.reader(f))


def test_clean_mask_erases_only_rim_blobs():
    m = disc_mask(120, 256, rim=True, cup_rim=True)
    c, st = rf.clean_mask(m)
    assert st["disc_erased"] == 1 and st["cup_erased"] == 1
    assert np.array_equal(c, disc_mask(120, 256))
    assert np.array_equal(m, disc_mask(120, 256, rim=True, cup_rim=True))   # input untouched
    c2, st2 = rf.clean_mask(disc_mask(120, 256))
    assert st2["disc_erased"] == st2["cup_erased"] == 0 and np.array_equal(c2, disc_mask(120, 256))


def test_untouched_photos_reproduce_automorph_and_rim_photos_recover(fake, tmp_path):
    clone, data = fake
    before = tree_digest(data)
    assert run(clone, data, tmp_path / "out", tmp_path / "work", 3) == 0
    assert tree_digest(data) == before                       # --data only read
    assert rf.main(["verify", "--data", str(data), "--out", str(tmp_path / "out")]) == 0
    # a rim blob also moves the photo's centring (AutoMorph centres on the whole mask), so read both tables
    orig = {r[0]: r for c in ("Macular_centred", "Disc_centred")
            for r in rows(data / f"Results/M3/{c}/Disc_cup_results.csv") if r[0] != "Name"}
    new = {r[0]: r for c in ("Macular_centred", "Disc_centred")
           for r in rows(tmp_path / f"out/Results/M3/{c}/Disc_cup_results.csv") if r[0] != "Name"}
    assert orig["img02.png"][1] == "-1" and new["img02.png"][1] != "-1"   # rim crescent: recovered
    assert orig["img04.png"][1] == "-1" and new["img04.png"][1] != "-1"
    assert new["img01.png"] == orig["img01.png"]
    with open(tmp_path / "out" / "rimfix_masks.csv") as f:
        changed = {r["Name"] for r in csv.DictReader(f) if r["disc_erased"] != "0" or r["cup_erased"] != "0"}
    assert changed == {"img02.png", "img04.png"}
    assert os.path.islink(tmp_path / "out/Results/M2/optic_disc_cup/resized/img01.png")
    assert not os.path.islink(tmp_path / "out/Results/M2/optic_disc_cup/resized/img02.png")


def test_verify_catches_a_changed_file(fake, tmp_path):
    clone, data = fake
    assert run(clone, data, tmp_path / "out", tmp_path / "work", 2) == 0
    p = tmp_path / "out/Results/M2/binary_vessel/macular_centred_binary_skeleton/img01.png"
    cv2.imwrite(str(p), np.zeros((64, 64, 3), np.uint8))
    assert rf.main(["verify", "--data", str(data), "--out", str(tmp_path / "out")]) == 1


def test_one_shard_equals_three(fake, tmp_path):
    clone, data = fake
    assert run(clone, data, tmp_path / "o1", tmp_path / "w1", 1) == 0
    assert run(clone, data, tmp_path / "o3", tmp_path / "w3", 3) == 0
    a = {k: v for k, v in tree_digest(tmp_path / "o1").items() if "centred" in k}
    b = {k: v for k, v in tree_digest(tmp_path / "o3").items() if "centred" in k}
    assert a == b and a   # zone images and the merged Disc_cup_results.csv files, byte for byte
    # and the merged rows are in AutoMorph's own (sorted) order, as one process writes them
    with open(tmp_path / "o3/Results/M3/Macular_centred/Disc_cup_results.csv") as f:
        names = [r[0] for r in list(csv.reader(f))[1:]]
    assert names == sorted(names)


def test_guards(fake, tmp_path):
    clone, data = fake
    with pytest.raises(SystemExit, match="M2"):
        run(clone, data, tmp_path / "M2out", tmp_path / "w", 2)
    (tmp_path / "exists").mkdir()
    with pytest.raises(SystemExit, match="exists"):
        run(clone, data, tmp_path / "exists", tmp_path / "w2", 2)
