"""recipe_compare.py: the development comparison the lockbox addendum is decided on."""
import numpy as np
import pandas as pd
import pytest

import recipe_compare as rc
from test_patient_cutoff import _photos


def _recipe(rng, seeds=(0, 1, 2, 3, 4), arm="mixed"):
    """The same patients for every seed (as on the real split); seeds differ a little."""
    one = pd.concat([_photos(130, 0.28, rng, "val", arm, 0), _photos(258, 0.21, rng, "test", arm, 0)],
                    ignore_index=True)
    out = []
    for s in seeds:
        z = np.log(one["p"] / (1 - one["p"])) + rng.normal(0, 0.3, len(one))
        out.append(one.assign(seed=s, p=1 / (1 + np.exp(-z))))
    return pd.concat(out, ignore_index=True)


def _sharper(d, lift):
    """The same patients and photos, the referable photos' scores pushed up (a better recipe)."""
    z = np.log(d["p"] / (1 - d["p"])) + lift * d["truth"].fillna(0)
    return d.assign(p=1 / (1 + np.exp(-z)))


def test_a_recipe_against_itself_is_not_adopted_and_reads_the_same():
    d = _recipe(np.random.default_rng(0))
    s, lines = rc.compare([("today", d), ("same", d.copy())])
    assert np.allclose(s.loc["today"].to_numpy(dtype=float), s.loc["same"].to_numpy(dtype=float), equal_nan=True)
    assert "do not adopt" in lines[0]
    assert s.loc["today", "rule@0.85_val_sens"] >= 0.85            # in-sample: the rule's own patients reach it


def test_a_better_recipe_is_adopted_and_catches_the_hard_patients():
    base = _recipe(np.random.default_rng(1))
    good = _sharper(base, 4.0)
    s, lines = rc.compare([("today", base), ("dev", good)])
    assert s.loc["dev", "spec@0.90"] > s.loc["today", "spec@0.90"] and s.loc["dev", "auroc"] > s.loc["today", "auroc"]
    assert "ADOPT" in lines[0]
    assert s.loc["dev", "hard_caught"] > s.loc["today", "hard_caught"]
    assert ("0.90" in lines[1]) == (s.loc["dev", "spec@0.90"] >= rc.SPEC_BAR_090)
    worse = _sharper(base, -1.5)                                      # spec@0.90 down: not adopted
    assert "do not adopt" in rc.compare([("today", base), ("dev", worse)])[1][0]


def test_recipe_specs_and_one_arm_per_recipe(tmp_path):
    assert rc.parse_recipe("dev=exp_dev/predictions.csv:mixed") == ("dev", "exp_dev/predictions.csv", "mixed")
    assert rc.parse_recipe("dev=predictions.csv") == ("dev", "predictions.csv", None)
    with pytest.raises(SystemExit):
        rc.parse_recipe("predictions.csv")
    rng = np.random.default_rng(2)
    both = pd.concat([_recipe(rng, (0,), "mixed"), _recipe(rng, (0,), "phone")], ignore_index=True)
    f = tmp_path / "predictions.csv"
    both.to_csv(f, index=False)
    with pytest.raises(SystemExit, match="one arm"):
        rc.load(str(f), None)
    assert set(rc.load(str(f), "phone")["arm"]) == {"phone"}
    out = tmp_path / "cmp" / "recipe_compare.txt"
    assert rc.main(["--recipe", f"a={f}:mixed", "--recipe", f"b={f}:phone", "--out", str(out)]) == 0
    assert "VERDICT 1" in out.read_text() and (tmp_path / "cmp" / "recipe_compare.csv").exists()
