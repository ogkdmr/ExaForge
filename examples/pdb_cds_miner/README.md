# Example: PDB coding-sequence (CDS) miner

One agent per PDB entry searches public databases and literature for the nucleotide coding sequence behind a deposited protein structure, verifies it by translation and alignment, and emits per-entity JSON with an evidence tier and provenance chain.

This is **an example workload, not part of the swarm machinery**. Nothing under `src/exaforge/` may depend on it. It exists to prove that a user can bring a folder of prompts, data and config and run a swarm job.

## Contents (vendored from the project workspace)
Copied from `braceal/pdb_cds_miner` @ `fc77bc4` (private workspace repo):

| File | What it is |
|---|---|
| `pdb_cds_mining_prompt.md` | Task prompt; the header `Task: Find the ground-truth CDS for PDB entry {PDB_ID}` is the one placeholder to fill per item |
| `pdb_codes.json` | JSON list of 261,031 PDB IDs: the work items |
| `case_register.json` | 36 hard, verified cases, usable as an evaluation set |

## Status
Skeleton plus data. The task manifest, output JSON Schema and input-list conversion get added here once the generic task-bundle format exists (see `plans/swarm.md`).
