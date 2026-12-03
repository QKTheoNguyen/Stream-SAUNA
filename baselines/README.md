# Baselines

Systems Stream-SAUNA is compared against. Each one lives in its own folder with
its own `pyproject.toml`, reads `anonbench` packs, and writes outputs in the
`anonbench.eval.protocol` format, so one scorer (`anonbench.eval.score`)
evaluates all of them together.

| System | Folder | Venv | Generate (protocol outputs) | Train |
|---|---|---|---|---|
| StarVC | [`starvc/`](starvc/README.md) | main repo `.venv` (torch 2.6) | `python -m starvc.eval.generate --export <run>/export --trials ... --out ...` | `baselines/starvc/scripts/experiment.sh launch ...` |
| StreamVoiceAnon | [`streamvoiceanon/`](streamvoiceanon/README.md) | `baselines/streamvoiceanon/.venv` (torch 2.4, Hydra) | `baselines/streamvoiceanon/.venv/bin/python -m sva_baseline.generate --trials ... --out ...` | `baselines/streamvoiceanon/launch.sh` |

Run every command from the repository root.

## Adding a baseline

1. Create `baselines/<name>/` with a `pyproject.toml` and one import package.
2. Implement the inference contract: `SAMPLE_RATE`, `set_target(wav)`,
   `convert(wav)` (mono `(time,)` in and out).
3. Wrap it in an `anonbench.eval.protocol.Converter` (`SAMPLE_RATE` +
   `convert_items(sources, references, ids)`) and write a generator that calls
   `anonbench.eval.protocol.run_generation` with it (see
   `starvc/starvc/eval/generate.py` or `streamvoiceanon/sva_baseline/generate.py`).
4. Use a separate venv if its dependencies clash with the main one (as SVA
   does). Install `anonbench` there with `--no-deps`.
5. Add a row to the table above.
