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
