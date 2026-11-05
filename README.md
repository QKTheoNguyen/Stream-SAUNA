# Stream-SAUNA

StarVC (Li et al. 2025, arXiv:2506.02414): voice conversion that generates text
tokens and Mimi audio tokens with one auto-regressive LM. Every module
(semantic encoder, speaker encoder, codec, LM, tokenizer) is swappable by name.

Spec: `docs/STARVC_SPEC.md`. Packaging rules: `docs/STANDALONE_ANONYMIZER_RULES.md`.
Experiments and training controls: `docs/EXPERIMENTS.md`.

## Install

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[hf,train,eval,dev]"
cp local.env.example local.env   # set STARVC_DATA, STARVC_RAW and per-job sbatch options
```

`local.env` is gitignored: it holds site paths and SLURM partitions. Train
configs refer to `${STARVC_DATA}`; source `local.env` before running Python
entry points by hand.

## Pipeline

```bash
scripts/download_libritts_r.sh                       # -> $STARVC_RAW
scripts/submit.sh pack                               # tar.gz -> $STARVC_DATA/packs (CPU)
scripts/submit.sh extract                            # cache Mimi codes + speaker embeddings (GPU)
scripts/experiment.sh launch configs/experiments/exp001-keepbest.yaml   # chained stage jobs
scripts/experiment.sh list                                              # all experiments, status, best val
# Logs: $STARVC_DATA/logs. Runs: $STARVC_DATA/runs/<experiment>/<stage>/
#   export/ (best val checkpoint; the next stage starts from it), export_last/, tb/, meta.json, train_config.yaml
python -m starvc.data.pool --export <run>/export --packs <train packs>
python -m starvc.eval.evaluate --export <run>/export --pack <packs>/test_clean --out <eval dir>
```

## Experiments

Every training run is versioned. A new idea is a new file
`configs/experiments/expNNN-<slug>.yaml` (`scripts/experiment.sh next` gives the
number) holding only overrides on `configs/train/<stage>.yaml`; unchanged stages
are reused from earlier experiments:

```yaml
description: Higher speaker-adapter dropout
stages:
  stage1_asr: {reuse: exp000-baseline}
  stage2_vc: {model.speaker_adapter.dropout: 0.3}
  stage3_joint: {}
```

`launch --dry-run` shows the plan. A relaunch resumes unfinished stages and skips
finished ones; a changed config is refused unless `--fresh`, which moves the old
run aside. Each run records its git commit (plus `code.patch` if the tree was
dirty) in `meta.json`. Checkpoints are deleted after a successful run unless
`keep_checkpoints: true`.

## Inference

```python
from starvc.inference import StarVC
vc = StarVC.from_pretrained("<run>/export")   # 24 kHz mono in and out
vc.set_target(target_wav)                     # or vc.set_target_from_pool("random")
out = vc.convert(source_wav); print(vc.last_text)
```

## Swapping a module

```python
from starvc import register
from starvc.modules.base import SemanticEncoder

@register("semantic_encoder", "my_causal")
class MyCausalEncoder(SemanticEncoder):
    sample_rate, frame_rate, output_dim, causal = 16000, 50.0, 512, True
    def forward(self, wav, lengths): ...  # -> (B, T, 512), (B,)
```

Then set `semantic_encoder: {name: my_causal}` in the model YAML. Cached
features are keyed by module config, so a new codec or speaker encoder needs a
new `starvc.data.extract` run.

## Tests

```bash
srun --time=00:10:00 --mem=8G .venv/bin/python -m pytest -q                       # CPU, ~30 s
# Real pretrained modules on a GPU; needs LibriSpeech-style <spk>/<chapter>/*.flac audio
STARVC_SLOW=1 STARVC_TEST_AUDIO=/path/to/LibriSpeech/train-clean-360 \
    srun --gres=gpu:1 .venv/bin/python -m pytest tests/test_real_modules.py
```
