# Morning summary (PRELIMINARY: written mid-night as a safety copy; the final version replaces it)

Everything is in `overnight/` of the `retinareach` worktree (`~/Documents/GitHub/Oculomics-retinareach-results`),
pushed to GitHub branch `retinareach`.

- Report drafts: `overnight/drafts/draft_v1.md` to the latest `draft_vN.md`.
- Assumptions: `overnight/ASSUMPTIONS.md`. Self-reviews: `overnight/REVIEW.md`.
- New code (tested): `camera_atlas.py`, `external_cutoffs.py`; tests in `tests/test_camera_atlas.py`,
  `tests/test_external_cutoffs.py`.
- Results on the Mac (git-ignored): `overnight/results/`; on the box: `~/Oculomics/exp_atlas*/`,
  `~/Oculomics/exp_external/`.

Headline so far: the frozen models rank every unseen camera well enough to pass at a correctly placed
cutoff, but the shipped cutoff lands at sensitivity 0.71 (DDR) to 0.99 (APTOS); label-free re-setting does
not fix it reliably; a small amount of structured local grading does, where the camera has ranking
headroom.
