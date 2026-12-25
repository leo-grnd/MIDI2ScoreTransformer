
import copy
import os
import shutil
import subprocess
import tempfile

from music21 import chord, expressions, stream

from midi2scoretransformer.constants import LD_PATH, MUSESCORE_PATH
from midi2scoretransformer.notation import Event, lay_out_staff, to_steps


def check_music21_can_read() -> None:
    """Reading sheet music relies on changes that only the custom version of music21 has.

    The official version is enough to write scores.
    """
    try:
        stream.Stream().stripTies(preserveVoices=False)
    except TypeError:
        raise ImportError(
            "Reading and comparing sheet music needs the custom version of music21. "
            "Install it with `pip install -r requirements.txt`."
        ) from None


def realize_spanners(s):
    to_remove = []
    for sp in s.recurse().getElementsByClass(expressions.TremoloSpanner):
        l = sp.getSpannedElements()
        if len(l) != 2:
            print("Not sure what to do with this spanner", sp, l)
            continue
        start, end = l

        offset = start.offset
        start_chord = None
        end_chord = None
        startActiveSite = start.activeSite
        endActiveSite = end.activeSite
        if start.activeSite is None:
            start_chord: chord.Chord = start._chordAttached
            offset = start_chord.offset
            startActiveSite = start._chordAttached.activeSite
        if end.activeSite is None:
            end_chord: chord.Chord = end._chordAttached
            endActiveSite = end._chordAttached.activeSite

        # We insert a tremolo expression on the start note
        # realize it, and then change every second note to have the pitch of the end note
        trem = expressions.Tremolo()
        trem.measured = sp.measured
        trem.numberOfMarks = sp.numberOfMarks
        start.expressions.append(trem)
        out = trem.realize(start, inPlace=True)[0]
        if start_chord:
            if len(start_chord.notes) == 1:
                startActiveSite.remove(start_chord)
            else:
                start_chord.remove(start)
        else:
            startActiveSite.remove(start)
        if end_chord:
            if len(end_chord.notes) == 1:
                endActiveSite.remove(end_chord)
            else:
                end_chord.remove(end)
        else:
            endActiveSite.remove(end)
        for i, n2 in enumerate(out):
            if i % 2 == 1:
                n2.pitch = end.pitch
            startActiveSite.insert(offset, n2)
            offset += n2.duration.quarterLength
        to_remove.append(sp)
    for sp in s.recurse().getElementsByClass(expressions.TrillExtension):
        l = sp.getSpannedElements()
        start = l[0]
        exp = [l.expressions for l in l]
        if not any(isinstance(e, expressions.Trill) for ex in exp for e in ex):
            if len(l) != 1:
                print("Not sure what to do with this spanner", sp, l)
                continue
            start.expressions.append(expressions.Trill())
            to_remove.append(sp)
    s.remove(to_remove, recurse=True)
    return s


def convert_with_musescore(in_path: str, out_path: str):
    with tempfile.TemporaryDirectory() as tmpdirname:
        suffix = in_path.split(".")[-1]
        shutil.copy(in_path, f"{tmpdirname}/test.{suffix}")
        # Update the environment variables
        env_vars = os.environ.copy()
        env_vars["LD_LIBRARY_PATH"] = LD_PATH + env_vars.get("LD_LIBRARY_PATH", "")
        env_vars["DISPLAY"] = ":0"
        env_vars["QT_QPA_PLATFORM"] = "offscreen"
        env_vars["XDG_RUNTIME_DIR"] = tmpdirname
        # Run the subprocess with the updated environment
        subprocess.run(
            [MUSESCORE_PATH, "-o", out_path, f"{tmpdirname}/test.{suffix}"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            env=env_vars
        )




def postprocess_score(mxl: stream.Score, makeChords: bool=False, inPlace=False) -> stream.Score:
    """We essentially roll our own "makeNotation" here because music21's is broken
    for non-ideal scores.

    The notes keep their place and their length. They are split at the bar lines and get their
    voices, rests, beams, stems, clefs and accidentals, see `notation.py`.

    Parameters
    ----------
    mxl : stream.Score
        The score to postprocess.
    makeChords : bool, optional
        Has no effect. Notes that start and end together are always merged into chords.

    Returns
    -------
    stream.Score
        The postprocessed score.
    """
    if not inPlace:
        mxl = copy.deepcopy(mxl)

    staves = [_take_notes(part) for part in mxl.parts]
    _remove_doubled_notes(staves)
    voices: dict[int, int] = {}
    for number, (part, (measures, starts, ends, events)) in enumerate(zip(mxl.parts, staves)):
        signatures, keys = _signatures(measures)
        for m in measures:
            m.removeByClass(["Clef"])
        clef = "bass" if number == 1 else "treble"
        above = [voices.get(start, 0) for start in starts]
        last = lay_out_staff(events, measures, starts, ends, signatures, keys, clef, above)
        voices = dict(zip(starts, last))
        part.coreElementsChanged(clearIsSorted=False)
    mxl.streamStatus.accidentals = True
    mxl.streamStatus.beams = True
    mxl.streamStatus.tuplets = True
    return mxl


def _take_notes(part: stream.Part) -> tuple[list[stream.Measure], list[int], list[int], list[Event]]:
    """Remove the notes and rests of a part, and return its measures, their times and the notes."""
    measures = list(part.getElementsByClass("Measure"))
    starts, ends, events = [], [], []
    length = 4.0
    for m in measures:
        if m.timeSignature is not None:
            length = m.timeSignature.barDuration.quarterLength
        start = to_steps(part.elementOffset(m))
        starts.append(start)
        ends.append(start + to_steps(length - m.paddingLeft))
        for v in list(m.voices) or [m]:
            voice = int(v.id) if isinstance(v, stream.Voice) and str(v.id).isdigit() else 1
            for element in v.notes:
                begin = start + to_steps(v.elementOffset(element))
                notes = element.notes if element.isChord else (element,)
                end = begin + to_steps(element.duration.quarterLength)
                events += [Event(begin, end, [n], voice, element.duration.isGrace) for n in notes]
        m.removeByClass(["Voice", "GeneralNote"])
    return measures, starts, ends, events


def _remove_doubled_notes(staves) -> None:
    """Keep the longest note if the same one is written twice, even in the other hand."""
    longest: dict[tuple, Event] = {}
    for *_, events in staves:
        for e in events:
            key_tuple = (e.start, e.notes[0].pitch.midi, e.grace)
            if key_tuple not in longest or e.end > longest[key_tuple].end:
                longest[key_tuple] = e
    kept = {id(e) for e in longest.values()}
    for *_, events in staves:
        events[:] = [e for e in events if id(e) in kept]


def _signatures(measures: list[stream.Measure]) -> tuple[list[tuple[int, int]], list[int]]:
    """Time signature and number of sharps that apply to each measure."""
    signatures, keys = [], []
    signature, sharps = (4, 4), 0
    for m in measures:
        if m.timeSignature is not None:
            signature = (m.timeSignature.numerator, m.timeSignature.denominator)
        if m.keySignature is not None:
            sharps = m.keySignature.sharps or 0
        signatures.append(signature)
        keys.append(sharps)
    return signatures, keys
