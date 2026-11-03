# Example: PDB coding-sequence (CDS) miner

One agent per PDB entry searches public databases and literature for the nucleotide coding sequence behind a deposited protein structure, verifies it by translation and alignment, and emits per-entity JSON with an evidence tier and provenance chain.

This is **an example workload, not part of the swarm machinery**. Nothing under `src/exaforge/` may depend on it.

## Inputs (not vendored)
The prompt template, the PDB ID list and the case register come from the private upstream repo `braceal/pdb_cds_miner` (unpublished). Keep a local clone and point the config at it:

```bash
export PDB_CDS_MINER_DIR=/path/to/pdb_cds_miner   # contains pdb_cds_mining_prompt.md, pdb_codes.json, case_register.json
```

The prompt is parameterized by its header (`Task: Find the ground-truth CDS for PDB entry {PDB_ID}`), so the swarm's template task fills one placeholder from each input record's ID field.

## Status
Skeleton only. The config (`swarm.yaml`), output JSON Schema and input-list conversion get added here once the generic `TemplateSwarmTask` exists (see `plans/swarm.md`, Phase 1).
