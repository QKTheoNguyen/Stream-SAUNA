# Stream-SAUNA

Streaming speaker anonymization. This repository holds the shared benchmark
(`anonbench`) and the baseline systems Stream-SAUNA is compared against.

## Layout

```
anonbench/            shared, model-agnostic: used by every system
  data/               corpus packing (pack), packed-corpus reader (packed), OpenVoice parallel data (parallel)
  eval/               trials, output protocol, metrics (ASR, speaker/privacy, emotion), DAST, scoring
baselines/            systems compared against (one folder each, own pyproject)
  starvc/             StarVC (Li et al. 2025): model, training, configs, tests
  streamvoiceanon/    StreamVoiceAnon: adapter, vendored upstream training, experiments/
scripts/              shared launchers: download, pack, parallel, eval (SLURM)
tests/                anonbench tests
```

Stream-SAUNA itself will live in a top-level package next to `anonbench`.
See [baselines/README.md](baselines/README.md) for each system's venv,
generation and training commands.

**Run every command from the repository root.** Config paths such as
`baselines/starvc/configs/starvc.yaml` and the launchers assume it.

## Install

The main venv holds `anonbench` and StarVC (StreamVoiceAnon has its own venv,
see its README):

```bash
uv venv .venv --python 3.11
uv pip install --python .venv/bin/python -e ".[eval,dev]" -e "baselines/starvc[hf,train,eval]"
cp local.env.example local.env   # set STARVC_DATA, STARVC_RAW, HF_HOME and per-job sbatch options
# Parallel-data generation only: OpenVoice V2 model code, without its pinned dependencies
uv pip install --python .venv/bin/python --no-deps "git+https://github.com/myshell-ai/OpenVoice.git"
```

Keep torch at 2.6 (quick-convert compatibility): if an install pulls a newer
one, reinstall `torch==2.6.0 torchaudio==2.6.0` from the cu124 index.

`local.env` is gitignored: it holds site paths and SLURM partitions.
`STARVC_DATA` is the data root of the whole project (packs, runs, eval
outputs, logs). Configs refer to `${STARVC_DATA}`; source `local.env` before
running Python entry points by hand.

## Data

```bash
scripts/download_libritts_r.sh      # -> $STARVC_RAW
scripts/submit.sh pack              # tar.gz -> $STARVC_DATA/packs (CPU)
scripts/submit.sh parallel          # OpenVoice V2 parallel sources (GPU array, needs openvoice)
```

System-specific steps (feature extraction, training) are in each baseline's README.

## Evaluation

Every system converts the same fixed trial files. Each one runs in its own venv
and writes audio plus a manifest. One scorer then evaluates all of them
together.

**1. Evaluation packs** (once):

```bash
python -m anonbench.data.pack --format librispeech --src $STARVC_DATA/raw/LibriSpeech-dev-clean.tar.gz --out $STARVC_DATA/packs/ls_dev_clean
python -m anonbench.data.pack --format librispeech --src $STARVC_DATA/raw/LibriSpeech-test-clean.tar.gz --out $STARVC_DATA/packs/ls_test_clean
python -m anonbench.data.pack --format iemocap --src /path/to/IEMOCAP --out $STARVC_DATA/packs/iemocap
```

**2. Trials** (once; fixed after that):

```bash
python -m anonbench.eval.trials --out $STARVC_DATA/eval/trials \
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
      --out $STARVC_DATA/eval/<name>/$P          # one generator per system, see baselines/README.md
  python -m anonbench.eval.score --trials $STARVC_DATA/eval/trials/$P.json \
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
  is re-implemented in `anonbench/eval/metrics/privacy.py`; it matches the reference
  pipeline to 1e-15 on the repository's B3, B5, T8-5 and clean embeddings.
- **Intelligibility**: Whisper-large-v3, Whisper's English normalizer.
- **Emotion** (`pip install -e .[emo]`): emotion2vec_plus_large. UAR = 4-class
  unweighted recall vs. the IEMOCAP label; MED = mean L2 distance of the
  utterance embeddings of original and converted audio (as quick-convert's `ser_med`).
- Optional: `--metrics secs` adds Resemblyzer `SECS-Res` (StarVC paper).

Model outputs are cached per run (`<run>/cache/`) and for the source audio
(`<trials dir>/cache/<protocol>/`), so adding a system only scores that system.
DAST weights (about 1.4 GB with WavLM-Large) download to `$TORCH_HOME` on first
use; set `DAST_CKPT_PATH` / `DAST_WAVLM_PATH` to use local copies.

## Tests

```bash
srun --time=00:10:00 --mem=8G .venv/bin/python -m pytest -q    # anonbench + StarVC, CPU, ~40 s
```

StarVC's GPU tests on real pretrained modules: see
[baselines/starvc/README.md](baselines/starvc/README.md#tests).
