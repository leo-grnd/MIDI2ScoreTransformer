# MIDI2ScoreTransformer
Code for the ISMIR 2024 paper ["End-to-end Piano Performance-MIDI to Score Conversion with Transformers"](https://arxiv.org/abs/2410.00210)

## Installation
Python 3.10 or newer is required. Download or clone this repository, then run in its folder:

```bash
pip install .
```

This installs what is needed to convert MIDI files. No other program is needed.

Then download `MIDI2ScoreTF.ckpt` from the ['Releases' section](https://github.com/TimFelixBeyer/MIDI2ScoreTransformer/releases) and place it where you like.

## Usage

```bash
midi2score song.mid --model MIDI2ScoreTF.ckpt
```

This writes `song.musicxml` next to the MIDI file. It can be opened with MuseScore and most other notation programs.

| Option | Meaning |
|---|---|
| `-o score.musicxml` | Where to write the score. With several MIDI files, the folder to write to |
| `-m`, `--model` | Path to the weights. By default, `MIDI2ScoreTF.ckpt` in the current folder |
| `--device` | `cpu`, `cuda` or `mps`. By default, `cuda` if there is one, otherwise `cpu` |
| `--fast` | Read the music once instead of at several speeds: faster, but less accurate |
| `--note-values double` or `halve` | Write all notes twice as long, or twice as short. The same music can be written in both ways, and only you know which one you prefer |
| `--tempo-map` | Play each bar of the score at the tempo of the performance, instead of a steady tempo |
| `--overwrite` | Replace scores that already exist |
| `-q`, `--quiet` | Do not show the progress |

The input should be a piano performance. Drum tracks are ignored.

### From Python

```python
from midi2scoretransformer import convert_file, load_model

# Load the model once, then use it for all the files
model = load_model("MIDI2ScoreTF.ckpt")

def progress(done, total):
    print(f"{done} of {total} notes")

score = convert_file("song.mid", "song.musicxml", model, progress=progress)
```

The options are the same: `fast=True`, `note_values=2` (or `0.5`) and `tempo_map=True`. The result is a [`music21`](https://www.music21.org) score. Leave out the second argument if it does not have to be saved.

`quantize_path("song.mid", model)` does the same with more technical options, such as the speeds at which the music is read.

### How it works

1. The transformer reads the performance by blocks of 512 notes, and writes 13 values for each note: its place in the bar, its length, its spelling, its hand, its voice, and so on. It reads each block at nine speeds, and the reading of which it is most sure is kept. With `--fast`, it reads it once.
2. The bar lines, the time signatures and the key signature are checked against the notes, because music repeats itself from bar to bar and the right key needs few accidentals. The notes never move in time. To keep what the model wrote, use `MultistreamTokenizer.detokenize_mxl(tokens, correct=False)`.
3. The page is laid out: chords, voices, rests, ties, beams, stems, clefs and accidentals.

## December 2026 update

Contributed by [leo-grnd](https://github.com/leo-grnd). The model and its weights are the same, but the code around them has been improved:

- **More accurate**: fewer errors in the notes, the bars and the key.
- **Pages that can be read**: beams, rests, correct accidentals, and a real piano part with two staves.
- **Faster and lighter**: 1.8 times faster on a CPU, or 3.7 times with `--fast`, with 30 % less memory.
- **Easier to use**: one command, one [Python function](#from-python), and an installation with common packages.

| | Before | After |
|---|---|---|
| Errors in the notes (MUSTER average, 14 pieces) | 11.28 | **10.14** |
| Wrong time signature | 47.5 % | **38.1 %** |
| Wrong key signature | 21.9 % | **15.5 %** |
| Mozart, sonata movement of 2,507 notes, on a laptop CPU | 37.6 s | **21.3 s** |

All the measurements, with examples and what got worse, are in [Results.md](Results.md).

## Evaluation and training
These parts need more packages:

```bash
pip install -r requirements.txt
```

- A [custom version of `music21`](https://github.com/TimFelixBeyer/music21) replaces the official one, to read the real scores. It fixes tie-stripping and contains various other tweaks.
- [`score_transformer`](https://github.com/TimFelixBeyer/ScoreTransformer) is installed for the score similarity metrics.
- [`muster`](https://github.com/TimFelixBeyer/amtevaluation.github.io) (fixes various memory leak issues of the original version) is compiled during the installation, which needs `sh` and `g++`. On Windows, download it, copy its `muster` folder into the `tools` folder of this repository, then run `pip install ziglang` and `python tools/scoring.py --compile`.

### Datasets
Please use this version of the ASAP-Dataset as it contains some fixes.

- `ASAPDataset`: [https://github.com/TimFelixBeyer/ASAPDataset](https://github.com/TimFelixBeyer/asap-dataset/tree/8cba199e15931975542010a7ea2ff94a6fc9cbee) (contains a few fixes for the ASAP dataset, make sure you select the correct commit for reproducibility and place the `asap-dataset` folder into the `data` folder).
- `ACPAS`: [https://cheriell.github.io/research/ACPAS_dataset/](https://cheriell.github.io/research/ACPAS_dataset/) (only download `metadata_R.csv` and `metadata_S.csv`, place them into a folder called `ACPAS-dataset` and put it into the `data` folder)

Afterwards, your `data` folder should look like this:
```
data
├── ACPAS-dataset
│   ├── metadata_R.csv
│   └── metadata_S.csv
└── asap-dataset
```

### Evaluation
1. In the `midi2scoretransformer` folder, run `python evaluation/run_eval.py --split test --model path/to/MIDI2ScoreTF.ckpt`.

The scripts in `tools` do the same in separate steps, show which mistakes are made, and also work on Windows. Each one explains its options at the top of the file.

### Setup (Training)
1. In the `midi2scoretransformer` folder, run `python dataset.py` to preprocess the datasets and populate the cache.
2. Run `python chunker.py` to create the beat-aligned chunks.
3. More instructions to follow

### Tests
`pytest` runs the tests. They need neither the weights nor the datasets.
