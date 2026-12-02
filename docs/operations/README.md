# Operations

This is the primary human entrypoint for Model-Zoo operations across phases 1 and 2.

- Model-Zoo owns phase 1 data gathering, curation, enrichment, and probe status tracking.
- Model-Zoo owns phase 2 ESD analysis and run outputs.
- Model-Research owns phase 3.

## Start Here

- `phase-contract.md` for the phase ownership split and canonical file contract.
- `curation.md` for the phase 1 curated outputs.
- [Analysis](analysis.md) for phase-2 commands, measurements, storage and supervision.
- [Collection status](analysis.md#collection-status-and-remaining-work) for
  the original goal, human-first design and removal directives, coverage,
  usability, storage/worker efficiency hypotheses and pilot/scale-up gates.

## Canonical Locations

- `data/curated/`
- `data/manual_audits/` if present
- `analysis_runs/phase2/` (local working folder; runs through 2026-11-27 are in `RpM-Kinshuk/zoo-legacy`)
- `esd_experiment/`
