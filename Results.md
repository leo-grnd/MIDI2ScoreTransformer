# Results of the December 2026 update

This page compares MIDI2ScoreTransformer before and after the update contributed by [leo-grnd](https://github.com/leo-grnd). "Before" is the previous version of this repository (commit `115432b`). The model and its weights are the same in both versions, only the code around them is different.

| | Before | After |
|---|---|---|
| Errors in the notes (MUSTER average, 14 pieces) | 11.28 | **10.14** |
| Wrong time signature | 47.5 % | **38.1 %** |
| Wrong key signature | 21.9 % | **15.5 %** |
| Missing rests, missing or useless accidentals | in most bars | **none** |
| Time for a sonata movement of 2,507 notes, on a laptop CPU | 37.6 s | **21.3 s**, or 10.2 s with `--fast` |
| Peak memory for this piece | 1.07 GB | **0.75 GB** |

13 of the 14 pieces have fewer errors in the notes, and the other one has as many.

## The same performance, before and after

The beginning of Brahms' Intermezzo Op. 118 No. 2, which is in 3/4:

![First bars of the Intermezzo, before and after](assets/brahms_op118_no2.png)

The bar lines are now at the right places. The note values are still twice as short as in the printed score: the same music can be written in both ways, and nothing in the performance tells which one the composer chose. If you prefer the other one, use `--note-values`. This is the Waltz Op. 39 No. 15 of Brahms, which is in 3/4 as well:

![First bars of the Waltz, with and without the option](assets/note_values.png)

On the 11 pieces of the second set where doubling is the right choice, this option lowers the errors on the duration of the notes from 73 to 29 %.

## Conditions

- **Test set:** the 14 pieces that the paper uses, from the [ASAP dataset](https://github.com/TimFelixBeyer/asap-dataset), in 59 performances recorded on a piano with sensors.
- **Second set:** 30 pieces from [PianoCoRe](https://zenodo.org/records/19186016) that are not in ASAP. They were transcribed from audio recordings by a program, like most MIDI files that people want to convert, and hold the mistakes of this transcription.
- **Choices:** all settings were chosen on the validation set of the paper, or on the scores that come with `music21`. The two sets above were only used to check the result.
- **Averages** are per piece, then over the pieces, so that a piece with 17 performances does not weigh more than another one.
- **Computer:** laptop with an Intel Core Ultra 5 135H (14 cores), 16 GB of memory, on mains power. Windows 11, Python 3.14, PyTorch 2.15 for CPU, 14 threads.

## Accuracy

![Errors on the test set, before and after](assets/results.svg)

All values are errors in %, measured by [tools/evaluate.py](tools/evaluate.py) with the two tools of the paper, MUSTER and the score similarity.

| | Test set, before | Test set, after | Second set, before | Second set, after |
|---|---|---|---|---|
| **MUSTER average** | 11.28 | **10.14** | 11.77 | **10.56** |
| Wrong pitch | 2.53 | **2.45** | 1.16 | **1.10** |
| Missing notes | 7.12 | **6.65** | 4.51 | **4.26** |
| Extra notes | 7.21 | **6.17** | 13.57 | **13.06** |
| Onset of the notes | 14.08 | **12.29** | 12.37 | **9.91** |
| End of the notes | 25.45 | **23.15** | 27.23 | **24.46** |
| Duration of the notes | 51.1 | **49.9** | 54.3 | **51.9** |
| Time signature | 47.5 | **38.1** | 61.0 | **42.2** |
| Key signature | 21.9 | **15.5** | **14.9** | 19.9 |
| Stem direction | 24.2 | **22.6** | 29.9 | **27.3** |
| Spelling of the notes | 5.7 | 5.8 | 9.7 | **8.0** |
| Wrong staff | 6.9 | 6.9 | 8.7 | 8.9 |

With the averages of the paper, which are over the performances, the MUSTER average goes from 11.03 to **10.16**. The paper gives 11.30.

Where the gains come from:

- **The notes: several readings.** The model reads the music at nine speeds, and the reading of which it is most sure is kept for each part of the piece. This alone lowers the MUSTER average to 10.19.
- **The bars: the music itself.** The model often draws the bar lines every three quarters in a piece in 4/4. Music repeats itself from one bar to the next, which shows how long the bars are. The notes do not move, only the bar lines do.
- **The key: the fewest accidentals.** The model often misses the key by one accidental, or announces flats while it writes sharps.

<details>
<summary>Results of each piece of the test set</summary>

| | Performances | MUSTER average, before | after | Time signature, before | after |
|---|---|---|---|---|---|
| Bach, Fugue BWV 846 | 1 | 5.5 | 5.3 | **0** | 44 |
| Beethoven, Sonata No. 10 (1st movement) | 1 | 8.6 | 7.1 | 84 | 85 |
| Brahms, Op. 118 No. 2 | 1 | 6.6 | 5.9 | 88 | **1** |
| Chopin, Ballade No. 1 | 17 | 7.8 | 7.6 | 85 | 81 |
| Debussy, Reflets dans l'eau | 2 | 16.1 | 12.0 | 61 | 60 |
| Haydn, Sonata No. 31 (1st movement) | 4 | 6.6 | 5.7 | 54 | **6** |
| Liszt, Gondoliera | 2 | 13.4 | 13.1 | 54 | **25** |
| Mozart, Sonata No. 12 (1st movement) | 4 | 6.1 | 5.3 | 0 | 1 |
| Prokofiev, Toccata | 8 | 6.8 | 6.4 | 0 | 1 |
| Rachmaninoff, Prelude Op. 23 No. 4 | 3 | 15.6 | 14.3 | 35 | 35 |
| Ravel, Ondine | 7 | 21.4 | 19.6 | 54 | **43** |
| Schubert, Impromptu Op. 90 No. 1 | 4 | 19.4 | 18.3 | **63** | 77 |
| Schumann, Arabeske | 2 | 13.4 | 10.9 | 78 | 75 |
| Scriabin, Etude Op. 8 No. 11 | 3 | 10.5 | 10.5 | 8 | **0** |

A piece that is written with all its values doubled counts as a wrong time signature.

</details>

## The page

These problems are not seen by the measures of the paper. They are counted by [tools/check_score.py](tools/check_score.py), for 100 bars.

| | Test set, before | Test set, after | Second set, before | Second set, after |
|---|---|---|---|---|
| Voices with missing rests | 229 | **0** | 279 | **0** |
| Useless accidentals | 123 | **0** | 82 | **0** |
| Missing accidentals | 129 | **0** | 109 | **0** |
| Short notes without a beam | 820 | **2.1** | 719 | **4.5** |
| Changes of time signature | 6.4 | **4.9** | 5.2 | **1.6** |

The scores also have a single piano part with a brace instead of two separate staves, a title, 2/4 and 6/8 bars (they were always written 4/8 and 3/4), pickup bars, clef changes, marks for the triplets, and the tempo of the performance.

## Speed

| | Bach, before | Bach, after | Mozart, before | Mozart, after |
|---|---|---|---|---|
| Notes | 754 | | 2,507 | |
| Loading the model | 5.4 s | 0.3 s | 5.4 s | 0.3 s |
| Predicting the notes | 8.8 s | 6.0 s | 28.2 s | 20.1 s |
| Writing the score | 0.8 s | 0.4 s | 4.0 s | 0.9 s |
| **Total, fastest of three runs** | **15.1 s** | **6.6 s** | **37.6 s** | **21.3 s** |
| Total with `--fast` | | 3.5 s | | 10.2 s |
| Peak memory | 1.07 GB | **0.62 GB** | 1.07 GB | **0.75 GB** |

The music is read nine times instead of once, and it still takes less time: the nine readings are done together, and the notes are generated without computing the same things again. With `--fast`, the music is read once, like before, and the conversion is 3.7 times faster than before for the sonata.

## What got worse

- **Fugues** can deceive the search for the bar lines, because their theme does not come back at regular places. The time signature of Bach's fugue BWV 846 was right, and is now wrong for 44 % of the notes.
- **The key on the second set** is right in fewer pieces: it is much worse in 3 of them, and much better in 2. The model was already good there.
- **The hand and the voice measured by MUSTER** are worse on the second set (from 27.8 to 33.0 %, and from 48.4 to 50.0 %), but better on the test set. These two values jump from nearly 0 to nearly 100 % on a single piece, in both directions. The share of the notes on the wrong staff did not change.
- **Grace notes** are found a little less often on the second set (2 instead of 5, out of more than 110).

## Other differences

| | Before | After |
|---|---|---|
| Converting a file | a few lines of Python | the command `midi2score`, or [`convert_file()`](README.md#from-python) with a progress report |
| Installation for converting | `transformers`, `lightning`, MUSTER to compile, and custom versions of packages | `pip install .`, with 4 common packages |
| Recent versions of `transformers` | the weights can not be loaded | not needed |
| Two runs on the same file | can give different scores after the first 512 notes | give the same score |
| Tempo | none | the average tempo, or the tempo of each bar with `--tempo-map` |
| Automatic tests | none | 121 |

## What has not been measured

- CUDA and the other devices. The faster generation is only used on the CPU.
- Linux and macOS, and Python 3.10.
- Training.

## How to reproduce these results

Install the packages for the evaluation, and MUSTER, as explained in the [README](README.md#evaluation-and-training). Put `asap-dataset` in `local/data`, and the weights in `local/weights`. The previous version also needs `lightning` and `transformers` 4.48.3. Then, from this folder:

```bash
git worktree add ../before 115432b

# accuracy, for each version
python tools/predict.py --split test --package ../before --output local/predictions/before
python tools/evaluate.py local/predictions/before --split test --package ../before
python tools/predict.py --split test --output local/predictions/after
python tools/evaluate.py local/predictions/after --split test --against local/predictions/before

# speed and memory
python tools/benchmark.py PIECE.mid --package ../before . --repeat 3
```

The previous version chooses at random between equal scores, so its results change a little from one run to the next.

## Sources of the pages shown here

Both were written by this program. The performance of the Intermezzo comes from the ASAP dataset, and the one of the Waltz from PianoCoRe. Both datasets are under the [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) license, which also applies to these two images.
