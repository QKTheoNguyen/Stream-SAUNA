# StreamVoiceAnon experiments

Variants of StreamVoiceAnon (for example a content encoder with a different
flow, to change the rhythm of the reconstructed speech). One folder per
variant:

```
experiments/
  <variant>/
    README.md        what changes, why, and results (link the runs in $STARVC_DATA)
    *.py             new or subclassed modules
    *.yaml           Hydra configs pointing at those modules
```

## Rules

1. **Never edit upstream.** `../upstream_training/` stays identical to the
   pinned upstream commit, and the installed `streamvoiceanonplus` package is
   never patched. A variant subclasses or replaces modules in its own folder.
2. **Same evaluation.** A variant writes outputs through
   `sva_baseline.generate`, so it is scored by `anonbench.eval.score` next to
   the pretrained model and the other baselines.
3. **Same data.** Training uses the anonbench packs, through
   `sva_baseline.training`.

## Hook points

Both paths build the content encoder (role `speech_tokenizer`, upstream class
`modules.vqgan.modules.firefly_encoder.FireflyArchitecture`) from a Hydra yaml
with a `_target_`. A variant swaps that yaml:

| Path | Where the yaml is chosen |
|---|---|
| Training (`sva_baseline/training/run.py`) | `speech_tokenizer.config_path` in upstream's stage configs (`upstream_training/configs/config_asr_bsq_8192.yaml`, `config_firefly_arvcasr_8192_delay0_8.yaml`) |
| Inference (`sva_baseline/anonymizer.py`) | `HELPERS["speech_tokenizer"]` in `StreamVoiceAnon.from_pretrained` |

There is no `--variant` option yet. It will be added with the first variant
and will select these yamls in both places.
