# Self-review log

## Review of draft v1 (11 December, about 04:05 UTC)

Weaknesses found, each fixed in v2 unless marked otherwise.

1. **Wrong inference: "tabletop cameras are the easy direction" (§3.3 point 4, §6).** DDR is also
   mostly tabletop cameras (Chinese hospitals) and it is the camera where the shipped cutoff under-refers.
   The direction of the error is not predictable from the camera's form factor. §6's argument that
   Messidor-2's binding risk is specificity is therefore too strong: it holds for Canon, Nikon and
   APTOS, not for DDR. Fix: restate as "both directions occur; the atlas cannot say which Messidor-2
   will take", and add the grade-mix argument (Messidor-2's referable photos are 76 % grade 2, the
   grade DDR misses most).
2. **No summary**, and the summary placeholder sits at the bottom. Fix: write it and move it to the top.
3. **The main recommendation (§5.1) has no numbers**; the grading-budget results now give them. Fix:
   a concrete protocol with numbers, and the safer variant (below).
4. **Both local methods aim exactly at the target**, so about half of sites land below 0.85. The draft
   notes this but proposes nothing. Fix: test aiming higher (budget at 0.875 / 0.90, running), and a
   cutoff with a finite-sample sensitivity guarantee (order-statistic tolerance bound), implemented and
   tested in v2.
5. **The user asked for brainstorming as well as tests.** v1 has no section of untested ideas. Fix: add
   one, each idea with why and how to test it cheaply.
6. **Mixed units in §3.2:** AUROC is per patient for phone/Canon/Nikon and per photo for DDR/APTOS, and
   the phone row is per fold (257 patients) while the others are whole datasets. Fix: say so in the
   table and drop the confusing "runs meeting both (phone)" cell or explain it.
7. **§2 does not say which model each historical number came from** (Canon-trained V4-Small at 384 px,
   phone-ceiling arms, the frozen V4-Medium recipe). A reader could compare numbers across models. Fix:
   name the model or recipe on each bullet.
8. **Citations to verify:** IDx-DR's pivotal trial (npj Digit Med 2018), DDR's and APTOS's provenance
   (China / India), DDR's grade-4 content (laser-treated eyes?). Fix: verify what can be verified;
   [VERIFY] the rest.
9. **§3.5 "camera-specific false-positive pattern" for Nikon is a guess.** Nothing tonight looked at the
   photos. Fix: either inspect the top-scoring grade-0 Nikon photos or downgrade the wording. [Partly
   TODO: photo inspection needs images pulled to the Mac.]
10. **Length and order:** sections 3.5 and 4 repeat each other; §5 items are uneven. Fix in v2/v3.
