# Amendment 1 to `vessel_prereg.json`: rim blobs in AutoMorph's disc mask

**Dated 11 December 2026. Written, committed and pushed before any registered vessel test was run.**
No association between a vessel measurement and any disease, covariate or label has been computed on
either dataset. `vessel_prereg.json` is unchanged: commit ab20336, sha256
`c2d6d4d21631a7f9f2ed83fd9bf4b6008a3ce23e21a8753e271efc5af2a1e213`.

## What was found

AutoMorph ran on BRSET Canon (box jobs 5213823, then 5218793 for M3) and on mBRSET (job 5213737).
The registered primary features (`CRAE_Knudtson_zone_b`, `CRVE_Knudtson_zone_b`) exist only for photos
whose disc/cup segmentation passes AutoMorph's validity check (`optic_disc_centre` in
`M2_lwnet_disc_cup/generate_av_results.py`). The check requires a disc box narrower and shorter than a
third of the image, the cup centre inside the disc box, and a cup smaller than the disc. A photo that
fails gets no zone B or C measurement.

| | macula-centred photos | failed the disc check | patients with any zone-B photo |
|---|---|---|---|
| BRSET Canon | 10,074 (plus 3 disc-centred) | 7,589 (75 %) | 1,832 of 5,410 (34 %) |
| mBRSET | 1,985 (plus 527 disc-centred) | 115 (6 %) | 1,019 of 1,049 (97 %) |

Cause: AutoMorph's disc model also marks bright crescents along the rim of the circular field of view,
which BRSET's Canon photos often show. AutoMorph's check counts every blob in the mask, because its step
meant to keep the two largest blobs marks them but removes none. So a rim crescent stretches the disc box
across the image, and the photo fails. In photos that pass, a smaller rim blob can still stretch the disc
box and move the zone centre.

Only image-processing quantities were examined: mask geometry, pass/fail counts, and a contact sheet of
12 BRSET photos with the disc and cup outlined. In every failed photo shown, the true disc and cup were
outlined correctly, alongside rim crescents.

## The amendment

**Rule.** Before AutoMorph's disc and zone step, any connected blob (8-connectivity) in the disc channel
(red) or the cup channel (blue) of AutoMorph's disc/cup mask (`Results/M2/optic_disc_cup/resized/`,
512 × 512) is erased if its centroid lies more than 0.40 × the mask width from the mask centre. AutoMorph's
code then runs unchanged on the cleaned masks: `optic_disc_centre`, the six M3 scripts and `csv_merge.py`.

- The rule applies to both datasets.
- Photos with no blob beyond the threshold are processed exactly as before.
- The tests, features, covariates, quality rule, patient averaging and corrections in `vessel_prereg.json`
  are unchanged.

**How the threshold was chosen.** For each dataset, 400 failed and 400 passing photos were drawn at random
(seed 0). The rule was evaluated on disc-check outcomes only. A re-implementation of AutoMorph's check
reproduced its pass/fail for all sampled photos.

| erase blobs centred beyond | BRSET failed photos recovered | BRSET passing photos changed / newly failing | mBRSET failed recovered | mBRSET passing changed / newly failing |
|---|---|---|---|---|
| 0.38 × width | 362 / 400 | 114 / 9 of 400 | 57 / 115 | 7 / 7 of 400 |
| **0.40 × width** | **363 / 400** | **108 / 1 of 400** | **41 / 115** | **5 / 5 of 400** |
| 0.42 × width | 359 / 400 | 108 / 1 of 400 | 15 / 115 | 2 / 2 of 400 |

0.40 was chosen because it recovers almost all BRSET failures while turning the fewest passing photos into
failures. On mBRSET it changes about 1 % of passing photos either way.

## Primary and secondary analyses

- **Primary:** the registered tests on the amended AutoMorph outputs
  (`AM_ROOT=/data/users4/dongye/automorph_rimfix`; results in `exp_vessels/`).
- **Secondary, always reported alongside:** the same tests on AutoMorph's outputs as first run
  (`AM_ROOT=/data/users4/dongye/automorph`; results in `exp_vessels_automorph_unmodified/`), labelled
  "AutoMorph as run, before amendment 1".
- Both are reported whatever they show.

## Checks before any test runs (if one fails, no test runs)

1. For every photo where no blob was erased, the regenerated zone images must be byte-identical to
   AutoMorph's own, and the disc/cup rows identical.
2. For those photos, the final feature rows (`Disc_Features.csv`, `Macular_Features.csv`) must equal
   AutoMorph's own to floating-point rounding.
3. A contact sheet of 24 randomly drawn cleaned photos, with disc and cup outlined, must show the disc
   found on the optic disc.

Code: `automorph_disc_rimfix.py` (erases the rim blobs and reruns `optic_disc_centre` in shards) and
`automorph_m3_parallel.py` (M3).
