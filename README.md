# mividia-boltz2-consensus

Compares two independent predictions of the same quantity over the same dataset:

* [**MIVIDIA**](https://github.com/LeonardoSilvaH/MIVIDIA-project) — classical
  docking. CoBDock pockets, PLANTS scores, Δ taken **within a matched pocket**.
* [**boltz2-mutation-screening**](https://github.com/LeonardoSilvaH/boltz2-mutation-screening)
  — deep-learning co-folding. Boltz-2 predicts a binding affinity per
  variant × drug directly from sequence.

Both screen the same 37 genes, 191 mutants and 137 drugs, and both report a
Δ against the wild type. Neither can check the other from inside itself.

This repository **imports from neither**. The two CSVs are the whole
interface, so each pipeline stays publishable on its own and this comparison
is a separate contribution rather than a dependency of either.

## Why bother

The two methods fail in uncorrelated ways, which is the entire value. Docking
mis-scores but knows exactly *where* it docked; a co-folding model has no
pocket bookkeeping at all but is not bound to a scoring function. So:

* **Where they agree**, the claim is much stronger than either alone.
* **Where they disagree**, MIVIDIA's pocket labels say *why* — and that is a
  mechanism the neural model structurally cannot supply.

The sharpest class of finding is only visible in the join: a pair where
Boltz-2 confidently predicts tighter binding and MIVIDIA reports the pocket
as `Lost`. The model is describing an interaction in a site the structural
evidence says the mutation removed. `pocket_lost_but_predicted.csv` is that
list.

## The one convention that matters

Both deltas are **negative when the mutant binds more tightly than the wild
type**:

| | units | direction |
|---|---|---|
| `delta_plants` | PLANTS CHEMPLP, arbitrary | more negative = better pose |
| `delta_pred` | log₁₀(IC50 / µM) | lower = tighter |

Nothing is flipped anywhere in this repository. That the conventions already
agree is luck, not design — so `test_build.py` pins it, and if either upstream
ever changes, the test fails instead of every category silently inverting.

**The two scales are not commensurable.** They are rank-correlated and their
signs are compared; they are never averaged. A single "consensus score" would
invent a quantity that does not exist, so `agreement` is a category.

## Install

```bash
pip install -r requirements.txt
```

pandas, numpy, scipy, matplotlib, pytest. RDKit is needed only for the
optional ligand annotation step.

## Running it

**1. Build the consensus table.**

```bash
python scripts/build_consensus.py \
    --mividia ../MIVIDIA-project/Analysis/03_compute_delta_scores/matched_pockets_scored.csv \
    --boltz2  ../boltz2-mutation-screening/boltz2_work/deltas.csv \
    --matched ../MIVIDIA-project/Analysis/02_matched_pockets/02_matched_pockets.csv \
    --out     Results
```

Pass **`matched_pockets_scored.csv`**, not `docking_summary.csv` — see
[Which pocket represents a pair](#which-pocket-represents-a-pair). Both work,
but only the first leaves the choice open.

`--matched` is optional but strongly worth passing: without it, a pair MIVIDIA
declined to score is merely absent. With it, the same pair is labelled
`pocket_lost` or `pocket_notdocked` — the difference between "no data" and a
result.

It exits non-zero if the two tables share no pairs at all, because that is a
key mismatch rather than a scientific finding.

### Which pocket represents a pair

MIVIDIA's step 03 writes **two** tables, and they are not interchangeable:

| file | grain |
|---|---|
| `matched_pockets_scored.csv` | every matched pocket — a pair appears once per surviving pocket |
| `docking_summary.csv` | one row per pair, already reduced |

The reduction in `docking_summary.csv` is:

```python
scored_df.sort_values("Mut_BestDockingScore").groupby([...]).first()
```

— the pocket where **the mutant scored best**. Since Δ = mutant − WT, that
selects on one arm of its own difference, with up to three candidate pockets
per pair. The surviving Δ is pulled toward "the mutant binds more tightly" by
construction. It's a winner's curse, not a bug, but it is not neutral either.

`--pocket-selection` chooses the rule when you pass the full table:

| rule | picks | bias |
|---|---|---|
| **`wt-rank1`** (default) | the WT's top-ranked pocket, from fpocket/p2rank | **none** — the detector ranks structures before any docking, so it cannot see either score |
| `median` | the pocket whose Δ is that pair's median | none — optimises nothing |
| `mutant-best` | MIVIDIA's own rule | toward *tighter* |
| `wt-best` | the WT's best-scoring pocket | toward *weaker* (the mirror) |
| `as-is` | no reduction; only for an already-unique file | — |

How much does it matter? On the test fixture, one pair has pockets at
Δ = −7.7, +3.1 and −24.1. `mutant-best` reports **−24.1**; `wt-rank1` reports
**−7.7**. Same pair, same file, a threefold difference in the headline
number — and in that run it moved a pair from `agree_weaker` to `disagree`.

A file that is already unique per pair is passed through untouched whatever
`--pocket-selection` says. The choice was made upstream and this repository
will not silently re-make it — but it does say so on stdout.

### All pockets, not just the chosen one

When the full table is supplied, `Results/consensus_per_pocket.csv` is written
alongside: one row per matched pocket, with boltz2's single Δ broadcast across
that pair's pockets. Deliberately asymmetric — co-folding has no notion of a
pocket — and it answers a narrower question: *how much did the selection rule
decide?*

Its `pockets_disagree` column flags pairs whose own pockets point in opposite
directions. For those, **no single-pocket Δ represents the pair at all**,
whichever rule picked it, and the main table's row should be read as one site
out of several rather than as that pair's answer.

**2. Analyse.**

```bash
python scripts/analyze_agreement.py --consensus Results/consensus.csv --out Results
```

**3. Figures.**

```bash
python scripts/make_figures.py --consensus Results/consensus.csv --out Results/Figures
```

**Optional — flag extrapolated affinities.** Needs RDKit.

```bash
python scripts/annotate_ligands.py \
    --root ../boltz2-mutation-screening/data/consolidated_projects \
    --out  Results/ligand_atoms.csv
```

then pass `--ligand-atoms Results/ligand_atoms.csv` to step 1.

## Are the two even talking about the same site?

This is the assumption everything else rests on, and nothing above checks it.
MIVIDIA's Δ belongs to a **named pocket** with known residues. Boltz-2's Δ
belongs to wherever the model happened to put the ligand — it reports one
affinity for the complex and no site at all. Two numbers can agree beautifully
about different places on the protein, and that agreement is worth nothing
while looking exactly like the real thing.

Boltz-2 does write the structure it predicted, so the site is recoverable: the
protein residues its ligand actually touches.

```bash
python scripts/compare_sites.py \
    --results         ../boltz2-mutation-screening/boltz2_work/results.csv \
    --pocket-residues ../MIVIDIA-project/Analysis/02_matched_pockets/02_pocket_residues.csv \
    --models-root     ../boltz2-mutation-screening/data/consolidated_projects \
    --matched         ../MIVIDIA-project/Analysis/02_matched_pockets/02_matched_pockets.csv \
    --out             Results/site_overlap.csv
```

then feed it back:

```bash
python scripts/build_consensus.py ... --site-overlap Results/site_overlap.csv
```

With it, `comparable` means the two pipelines agreed about the *site* as well
as producing numbers. A pair whose sites differ is excluded from the
correlation and the concordance table — it is not evidence about anything.
A pair with no site data is **unknown, not excluded**: absence of the check
never quietly shrinks the evidence.

### The numbering trap

Boltz-2 folds from sequence and numbers its output **1..N**. MIVIDIA's pockets
carry the **AlphaFold model's** numbering. Those coincide only when the model
starts at residue 1 with no gaps.

Compared directly, every pair would come back with near-zero overlap — which
reads as *"the two pipelines disagree about the site"* rather than as a units
error. That is the most plausible-looking wrong answer available here, so
`compare_sites.py` rebuilds the real mapping from each model's own CA order,
exactly as boltz2's `common.py` reads its sequence, and `--models-root` is
required for that reason.

If the run reports that **no** pair shares a site, suspect the numbering
before believing the result. It says so on stderr.

### What it measures

| column | meaning |
|---|---|
| `n_boltz` | residues within 4.5 Å of the predicted ligand (`--cutoff`) |
| `n_mividia` | residues lining the matched pocket, mutant side (`Shared` + `MutantOnly`) |
| `overlap_coefficient` | shared ÷ smaller set — **the fair measure here** |
| `jaccard` | shared ÷ union, kept for reference |
| `ligand_centre_distance` | Å from the predicted ligand centroid to the pocket centre, after superposition |
| `same_site` | `overlap_coefficient ≥ --min-overlap` (default 0.5) |

A contact shell is tighter than a detected pocket, so Jaccard systematically
understates a genuine match — the same reason MIVIDIA's own
`02b_matching_report.py` reports both. Judge on the overlap coefficient.

Residues are the primary comparison, not coordinates: the two structures live
in unrelated frames (one an AlphaFold model, one a fresh Boltz-2 fold), so
coordinates mean nothing until superposed, while residue numbers are shared
ground. `ligand_centre_distance` is a second opinion — it uses Kabsch
superposition on shared CA atoms and reports its own RMSD so you can tell
when the superposition itself was poor.

Only mutant structures are compared: MIVIDIA's residues are keyed by mutation,
and the mutant pocket is what the mutant's ligand should be judged against.
Using every role would compare the mutant's ligand to the wild type's pocket.

### Ligand against ligand, in angstroms

`compare_sites.py` compares Boltz-2's **ligand** against MIVIDIA's **pocket**.
That asymmetry is avoidable: a PLANTS score belongs to a pose, and CoBDock
records every pose's centroid under `center_x/y/z` in `pose_data.json` — the
same file steps 02 and 03 already read. So the MIVIDIA side can be a ligand
too, at no extra cost and without touching the multi-gigabyte result tree.

```bash
python scripts/compare_centroids.py \
    --pose-data   <cobdock results>/pocket_locations/pose_data.json \
    --results     ../boltz2-mutation-screening/boltz2_work/results.csv \
    --matched     ../MIVIDIA-project/Analysis/02_matched_pockets/02_matched_pockets.csv \
    --models-root ../boltz2-mutation-screening/data/consolidated_projects \
    --out         Results/centroid_distance.csv
```

It feeds `--site-overlap` exactly like `site_overlap.csv`; the loader takes
either file.

| column | meaning |
|---|---|
| `pose` / `plants_score` | the pose MIVIDIA's Δ came from — lowest CHEMPLP in the matched mutant pocket |
| `centroid_distance` | Å between *that* pose and Boltz-2's ligand, after superposition |
| `top_pose` / `top_distance` | the closest of the top `--top-poses` by score (default **3**) |
| `nearest_pose` / `nearest_distance` | the closest pose in the pocket at *any* rank — a diagnostic, not evidence |
| `superposition_rmsd` | how well the two frames were aligned. **Read this first** |
| `n_core` / `n_superposed` | residues in the final fit, and residues available |
| `same_site` | `top_distance ≤ --max-distance` (default **6 Å**, exploratory) |

`same_site` keys on `top_distance`, not `centroid_distance`. CHEMPLP's
ranking *within* a pocket is not authoritative — the runner-up is often a
fraction of a unit behind — so the fair question is whether Boltz-2 agreed
with any placement PLANTS liked, not with the single one it ranked first.
`--top-poses 1` restores the strict reading.

### Every matched pocket, not one

Step 02 can match **more than one pocket** for the same pair, and both the
pose and the pocket are things Boltz-2 might agree with. So every matched
mutant pocket is compared, each superposed in its own local frame — the
alignment is centred on the pocket, so it cannot be shared between them.

Two files come out:

| file | one row per |
|---|---|
| `centroid_distance.csv` | pair — whichever matched pocket Boltz-2 came closest to |
| `centroid_distance_per_pocket.csv` | pair × pocket — everything, nothing chosen |

Keeping the closest pocket is **selection on the outcome being measured** —
the same winner's curse as picking a pocket by `Mut_BestDockingScore`. So the
run also reports how many pairs agree in the *top-ranked* pocket alone, which
is the number nothing was selected on. Quote that one, and use the best-of-N
as the upper bound it is. `n_pockets` says how many were available.

This was also a bug: the lookup previously kept whichever matched row came
last, so a pair whose ligand sat in its second pocket read as a site
disagreement, arbitrarily and silently.

6 Å is deliberately loose. A drug-sized ligand is itself 5–10 Å across, so
centroids within 6 Å overlap substantially — but this is a threshold for
looking, not a claim about what counts as the same pose. Change it with
`--max-distance` and see how the agreement statistics move.

Read `nearest_distance` beside `centroid_distance`. When the best-scoring pose
is far away but another pose in the same pocket is close, the two pipelines
found the **same site and disagreed about which placement wins** — a different
and much milder failure than landing on opposite ends of the protein.

### Read `superposition_rmsd` before anything else

A bad alignment and a genuinely different site both produce a large distance,
and only the RMSD tells them apart. If the median RMSD is of the same order as
the median distance, the alignment *is* the result and the distances mean
nothing. The run says so on stderr above 5 Å.

This is not hypothetical here. These are **full-length** AlphaFold models:
19–44% of their residues sit below pLDDT 70, and ALK (1620 residues) is 44%.
Those tails and linkers are placed arbitrarily by AlphaFold and differently by
Boltz-2, and in a global least-squares fit they outvote the folded core —
dragging the ligand with it and reporting a site disagreement that is really
an alignment failure.

So the superposition is **local**: only residues within `--radius` (default
20 Å) of the pocket take part, followed by outlier rejection on what remains.
The alignment uses backbone only, so the ligand is still free to land
somewhere else — it is not assumed into place. `--radius 0` restores the
global fit, which is mainly useful for seeing how bad it was.

`n_core` is the guard against self-flattery: trimming always lowers RMSD, so
the refinement never cuts past 40% of where it started, and reports what it
kept.

The numbering trap applies here for the same reason as above: `--models-root`
supplies the reference frame CoBDock docked into.


## Agreement categories

One label per (gene, mutation, drug). `agree_*` and `disagree` are the
evidence; everything else records *why* a pair could not be compared.

| label | meaning |
|---|---|
| `agree_tighter` / `agree_weaker` | both pipelines, same direction |
| `disagree` | both called a direction, opposite ones |
| `one_neutral` | one inside its deadband, one not |
| `both_neutral` | neither delta clears its deadband |
| `pocket_lost` | boltz2 scored it; MIVIDIA found no surviving pocket |
| `pocket_notdocked` | the pocket survived, but was not docked |
| `pocket_unresolved` | no residue data to resolve the pocket |
| `boltz2_only` | no MIVIDIA row, and no pocket file to explain it |
| `mividia_only` | boltz2 has no prediction for the pair |

The deadbands (`--plants-eps`, default 1.0; `--pred-eps`, default 0.1) set how
small a delta has to be before it is called no direction at all.

The PLANTS default is sized from CoBDock's own `pose_data.json` in
MIVIDIA-project — 11,400 poses over 1,140 pockets in each of the two results
sets:

| | results_semifinal | KRAS_MYC_results |
|---|---|---|
| `total_score` range | −40 to −115, median −68 | same |
| median \|Δ\| | 7.8 | 3.8 |
| share `eps = 1.0` calls neutral | 6.9% | 15.3% |

So 1.0 is a light touch against a score spanning ~75 units. Those deltas were
taken by lining up pocket *ids* rather than by MIVIDIA's residue matching, so
they size the scale — they are not themselves a result.

`--pred-eps` of 0.1 log₁₀ units is a ~26% change in IC50.

Neither is a noise floor in the strict sense: that would need replicate runs
of the same complex, which neither pipeline currently does. Both stay
command-line flags for that reason.

## What counts as evidence

`comparable` is true only when both pipelines answered, the mutant model is
not known-broken, and the affinity is not an extrapolation. Everything else
stays in the table, labelled — nothing is silently dropped.

Two exclusions are inherited from the dataset and apply to **both** pipelines
at once, which is why they are flagged rather than filtered upstream:

* **Three mutant models** (`FGFR2/pS252W`, `KIT/pD816Y`, `MYC/pP74A`) are not
  clean single substitutions of their wild type. `suspect_model` carries the
  reason. They would otherwise look exactly like a strong finding.
* **Ligands above 56 heavy atoms** are outside Boltz-2's affinity training
  range (it accepts up to 128). A disagreement there is much weaker evidence
  than one inside the range. `affinity_extrapolated` marks them, when ligand
  counts are supplied.

## The cross-check worth running first

`overlap_vs_agreement.csv` bins pairs by the residue overlap MIVIDIA matched
the pocket on, and scores each bin against Boltz-2 independently.

MIVIDIA's own `02b_matching_report.py` argues for `MIN_RESIDUE_OVERLAP = 0.5`
from the distribution of the overlaps themselves — it has no outside
reference. This table is that reference. If pairs matched on thin residue
evidence agree with Boltz-2 no better than chance while pairs above the cutoff
agree well, the cutoff is doing real work. If agreement is flat across the
bins, it is not.

## Figures

| file | what it shows |
|---|---|
| `agreement_scatter.png` | Δ vs Δ, shaded by residue overlap. No identity line — the axes are different units. The quadrants carry the reading. |
| `heatmaps/<GENE>.png` | the mutation × drug heatmap, both pipelines, identical cell order, **separate colourbars**. Hatched cells are not scored by that pipeline. |
| `correlation_by_gene.png` | Spearman per gene with its n, so one well-sampled gene cannot carry a global number. |

Each heatmap panel keeps its own scale on purpose: a shared colourbar across
two different units would claim a correspondence that does not exist.

## Tests

```bash
python -m pytest tests -q
```

The fixtures are small hand-built CSVs covering every agreement category,
both mutation-key separators MIVIDIA has used (`KRAS-G12D` and `KRAS.G12D`),
AlphaFold's `p` prefix, a suspect model, and a lost pocket. They exist because
**neither pipeline has been run to completion yet** — this layer was built
against the schemas, so the tests are what stand in for real data until there
is some.

The key tests are the boring-looking ones: `pP74A` must normalize to
`MYC-P74A` and not `MYC-74A`, and negative must mean tighter on both sides.
Those two are where a silent, total failure would come from.

## License

MIT — see [LICENSE](LICENSE).
