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

## Review of draft v2 (about 04:15 UTC)

Fixed from review 1: the tabletop inference (now "direction not predictable from camera type"); summary
at the top; numbers in the protocol; mixed units labelled; each historical bullet names its model;
IDx-DR citation verified against the paper (PMC6550188); APTOS and DDR provenance verified against the
GDRBench README (DDR's camera and hospital counts still [VERIFY], from a secondary review).

New weaknesses:

1. **§4.3 is still a TODO.** The guarantee job has finished: fill it, with the key reading that the
   guarantee is cheap where the ranking has headroom (APTOS, Nikon) and very expensive where it does not
   (DDR, the phone itself).
2. **The Nikon false-positive explanation is still a TODO.** Now answered from BRSET's own labels: the
   Nikon grade-0 photos are almost all from people without diabetes (5,266 of 5,287), and the flagged ones
   are mostly other retinal disease (vascular occlusion 56 %, haemorrhage 50 % flagged; 57 % of the 150
   most-flagged have another finding). This changes the reading of Nikon's specificity: part of it is an
   off-label population, and part is referral of eyes that need referral anyway.
3. **§6.1's protocol is not a decision rule yet.** Make it one, driven by the simulations: rate at
   low-prevalence sites; the guaranteed cutoff once 50 referable patients are graded; and use the
   graded non-referable patients to check whether the camera can meet both targets at all.
4. **§7 (Step 1) interrupts the flow** between recommendations and the Messidor-2 section; fold it into §8.
5. **§8 lacks the Nikon rule comparison** run tonight: rule B adds no sensitivity on Nikon (0.959 vs 0.956
   on IDx-DR's definition) and costs 0.014 specificity; 0.875 drops Nikon runs meeting both from 20 to 16.
6. **§5.6 quality:** add AutoMorph's per-camera pass rates (Canon 10,077 of 10,586 photos, 95 %; phone
   2,512 of 5,163, 49 %).
7. **The summary is too long** (five dense bullets). Tighten.
8. **Still open:** the mixed + Nikon training result (jobs running, about 06:00-06:30 UTC).

## Review of draft v3 (about 04:20 UTC)

Fixed from review 2: §4.3 filled (with the two cells that fell short named and explained); the Nikon
false positives explained from BRSET's own finding columns; §6.1 a decision rule; Step 1 folded into the
Messidor-2 section with the Nikon rule check; per-camera AutoMorph quality rates; summary shortened.

New weaknesses:

1. **§4.4 is still a TODO,** and its first result is a negative one: protocol v1 certified the phone in
   19-34 % of simulated sites, and certified phone sites met both targets only 26-28 % of the time. The
   cause is a selection effect: the sensitivity guarantee holds on average over all draws, but
   certification picks the draws whose cutoff landed high, which on a tight camera are the ones with weak
   sensitivity. The report must say this plainly, not bury it.
2. **The fix (protocol v2) was written after seeing v1 fail.** Its guarantee is mathematical (union bound,
   P(certified and failing) <= 0.20), not tuned, but the report must say it came second.
3. **§8 idea 2 (certify specificity too) is now implemented** as v2: move it out of "ideas".
4. **The summary's protocol bullet** must state where it works (cameras with ranking headroom) and where
   it does not (the phone, DDR), since that is the most useful single finding for the project's own
   camera.
5. **No figure.** A single chart of shipped-cutoff sensitivity against oracle specificity per camera
   would carry §3 at a glance. Deferred: tables carry the numbers; noted as optional.
6. **Still open:** the mixed + Nikon training result (evaluation job 5214227 chained on the training array).

## Review of drafts v4-v7 (about 05:15 UTC)

Fixed since review 3: §4.4 filled with both protocol versions (v2 marked as written second); the phone's
protocol rows reported as inconclusive (too small a simulated site) instead of explained by a selection
effect; glossary added; the camera-type argument rewritten ("all three are non-phone cameras, two
over-refer, one under-refers") without the unverified "both tabletop"; DDR's PDR misses looked at
(thumbnails); figure added; prevalence-error table added; DDR primary citation added; the training and
augmentation results added as §3.6, and the summary and recommendation 3 rewritten around them.

Numbers in v7's new tables re-checked against `compare.txt` (both arms); two rounding inconsistencies with
§3.2 fixed (Nikon AUROC 0.978, DDR specificity 0.967).

Remaining weaknesses, for the final edit:

1. **Length.** About 32 KB. The reader needs the summary, §3.2-3.3, §4.4 and §6; §2 and §4.1-4.3 are
   supporting. Fix: keep everything (the author asked for over-revision rather than loss), but make the
   summary self-sufficient and add a one-line reading guide under it.
2. **The 20 %-overstatement rule (§4.2) was chosen after seeing its table.** It is labelled as such; keep
   the label.
3. **Two [VERIFY] remain** (DDR's camera/hospital counts; DDR's PDR misses at full resolution). Both are
   marked; neither changes a conclusion.
4. **The vessel study (Goal 2) is still running** and is outside this report's scope; mention it only in
   the morning summary.

## Review of the final version (about 05:30 UTC)

- Summary claim "Nikon's false positives are mostly other eye disease" was an overstatement: photos with
  another finding account for about half of grade-0 Nikon referrals (57 % only among the 150 most
  referred). Fixed in the summary, §3.4 and §5.
- §3.6: the comparison is on the phone, DDR and APTOS (not only the latter two); seed-ensemble AUROC gain
  is 0.001-0.007, not "about 0.007"; "none moves the cutoff toward the right place" was too strong (the
  third camera moved DDR 0.04 the right way and APTOS the wrong way). Fixed.
- All numbers in the new tables re-checked against the result files. No [TODO] left; two [VERIFY] remain
  in the report (DDR's camera/hospital counts; DDR's PDR misses at full resolution), two in ASSUMPTIONS.
