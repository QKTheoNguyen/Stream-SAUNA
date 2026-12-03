# Stream-SAUNA

StarVC (Li et al. 2025, arXiv:2506.02414): voice conversion that generates text
tokens and Mimi audio tokens with one auto-regressive LM. Every module
(semantic encoder, speaker encoder, codec, LM, tokenizer) is swappable by name.

## Install

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[hf,train,eval,dev]"
cp local.env.example local.env   # set STARVC_DATA, STARVC_RAW, HF_HOME and per-job sbatch options
# Parallel-data generation only: OpenVoice V2 model code, without its pinned dependencies
uv pip install --python .venv/bin/python --no-deps "git+https://github.com/myshell-ai/OpenVoice.git"
```

`local.env` is gitignored: it holds site paths and SLURM partitions. Train
configs refer to `${STARVC_DATA}`; source `local.env` before running Python
entry points by hand.

## Pipeline

```bash
scripts/download_libritts_r.sh                       # -> $STARVC_RAW
scripts/submit.sh pack                               # tar.gz -> $STARVC_DATA/packs (CPU)
scripts/submit.sh extract                            # cache Mimi codes + speaker embeddings (GPU)
scripts/submit.sh parallel                           # OpenVoice V2 parallel sources (GPU array, needs openvoice)
scripts/experiment.sh launch configs/experiments/exp001-keepbest.yaml   # chained stage jobs
scripts/experiment.sh list                                              # all experiments, status, best val
# Logs: $STARVC_DATA/logs. Runs: $STARVC_DATA/runs/<experiment>/<stage>/
#   export/ (best val checkpoint; the next stage starts from it), export_last/, tb/, meta.json, train_config.yaml
python -m starvc.data.pool --export <run>/export --packs <train packs>
python -m starvc.eval.evaluate --export <run>/export --pack <packs>/test_clean --out <eval dir>
```

## Comparing systems

Every system converts the same fixed trial files. Each one runs in its own venv
and writes audio plus a manifest. One scorer then evaluates all of them
together.

**1. Evaluation packs** (once):

```bash
python -m starvc.data.pack --format librispeech --src $STARVC_DATA/raw/LibriSpeech-dev-clean.tar.gz --out $STARVC_DATA/packs/ls_dev_clean
python -m starvc.data.pack --format librispeech --src $STARVC_DATA/raw/LibriSpeech-test-clean.tar.gz --out $STARVC_DATA/packs/ls_test_clean
python -m starvc.data.pack --format iemocap --src /path/to/IEMOCAP --out $STARVC_DATA/packs/iemocap
```

**2. Trials** (once; fixed after that):

```bash
python -m starvc.eval.trials --out $STARVC_DATA/eval/trials \
    --vpc-lists $STARVC_DATA/eval/lists/vpc2024 \
    --dev-pack $STARVC_DATA/packs/ls_dev_clean --test-pack $STARVC_DATA/packs/ls_test_clean \
    --emo-pack $STARVC_DATA/packs/iemocap --pool-pack $STARVC_DATA/packs/train_clean_360
```

`--vpc-lists` holds the VPC 2024 LibriSpeech lists
(`{dev,test}_{enrolls,trials}.csv`, as in `data/shared` of the
[LID repository](https://github.com/Speech-Interaction-Technology-Aalto-U/LID)).

**3. Generate and score** each protocol:

```bash
for P in vpc emo; do
  python -m starvc.eval.generate --export <run>/export --trials $STARVC_DATA/eval/trials/$P.json \
      --out $STARVC_DATA/eval/<name>/$P
  python -m starvc.eval.score --trials $STARVC_DATA/eval/trials/$P.json \
      --runs $STARVC_DATA/eval/<name>/$P $STARVC_DATA/eval/sva-pretrained/$P --table $STARVC_DATA/eval/$P.md
done
```

| protocol | data | items | metrics |
|---|---|---|---|
| `vpc` | LibriSpeech dev-clean + test-clean, VPC 2024 lists | 3126 (dev 343 enroll + 1348 trials, test 438 + 997) | WER/CER (test), SECS-DAST, EER ignorant/lazy (test), LID: ALID, PDR, LID+, LID_max (lazy-informed, calibrated on dev) |
| `emo` | IEMOCAP, 4 classes, all sessions | 5531 | WER/CER, UAR, MED |

Every utterance is converted towards one clip of 100 fixed train_clean_360
speakers. The `source` row scores the unconverted audio (EER/LID: clean vs.
clean; UAR: the recognizer's ceiling).

- **Privacy**: [DAST](https://github.com/monkeyDarefeen/DAST), the attacker ASV of
  the Voice Privacy Challenge 2026 (`--dast-preset paper1_epoch2|paper1_epoch4`).
  LID ([Local Information Disclosure](https://github.com/Speech-Interaction-Technology-Aalto-U/LID))
  is re-implemented in `starvc/eval/metrics/privacy.py`; it matches the reference
  pipeline to 1e-15 on the repository's B3, B5, T8-5 and clean embeddings.
- **Intelligibility**: Whisper-large-v3, Whisper's English normalizer.
- **Emotion** (`pip install -e .[emo]`): emotion2vec_plus_large. UAR = 4-class
  unweighted recall vs. the IEMOCAP label; MED = mean L2 distance of the
  utterance embeddings of original and converted audio (as quick-convert's `ser_med`).
- Optional: `--metrics secs` adds Resemblyzer `SECS-Res` (StarVC paper).

Model outputs are cached per run (`<run>/cache/`) and for the source audio
(`<trials dir>/cache/<protocol>/`), so adding a system only scores that system.
DAST weights (about 1.4 GB with WavLM-Large) download to `$TORCH_HOME` on first
use; set `DAST_CKPT_PATH` / `DAST_WAVLM_PATH` to use local copies. Baselines
live in `baselines/`, for example [StreamVoiceAnon](baselines/streamvoiceanon/README.md).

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
