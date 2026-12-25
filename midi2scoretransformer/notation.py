"""Lay out the notes of a staff: chords, voices, rests, ties, beams, stems, clefs and accidentals.

The functions work on plain events, bar by bar, so that music21 objects are only created once at
the end. Times are whole numbers, to keep triplets exact.
"""
from collections import Counter
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from music21 import beam, chord, clef, duration, note, pitch, stream, tempo, tie

QUARTER = 3360  # time steps in a quarter note: can be divided by 32, 3, 5 and 7
EIGHTH, SIXTEENTH, SHORTEST = QUARTER // 2, QUARTER // 4, QUARTER // 16
FINEST = QUARTER // 24  # the grid of the model

# Lengths that a single note symbol can show, without and with a triplet
PLAIN = {int(q * QUARTER) for q in (6, 4, 3, 2, 1.5, 1, 0.75, 0.5, 0.375, 0.25, 0.1875, 0.125, 0.0625)}
TRIPLET = {QUARTER * a // b for a, b in ((8, 3), (4, 3), (2, 3), (1, 3), (1, 6), (1, 12), (1, 24))}
FLAGS = {"eighth": 1, "16th": 2, "32nd": 3, "64th": 4, "128th": 5}

# Middle line of the staff, as a number of steps from the lowest C of music21
MIDDLE_LINE = {"treble": 35, "bass": 23}
VOICES_PER_STAFF = 4  # the second staff starts with the voice 5, like in most music software
CLEF_CHANGE_COST = 10  # in steps beyond the second ledger line
SHARPS = "FCGDAEB"


@dataclass
class Event:
    """A note or a chord."""

    start: int
    end: int
    notes: list
    voice: int = 1
    grace: bool = False
    tied_before: bool = False
    tied_after: bool = False
    element: object = field(default=None, repr=False)


def to_steps(quarters) -> int:
    return round(Fraction(quarters).limit_denominator(QUARTER) * QUARTER)


def to_quarters(steps: int):
    value = Fraction(steps, QUARTER)
    return float(value) if value.denominator in (1, 2, 4, 8, 16, 32, 64) else value


def make_chords(events: list[Event]) -> list[Event]:
    """Join the notes that start and end together. Grace notes follow each other instead."""
    joined: dict[tuple, Event] = {}
    result = []
    for e in events:
        key = (e.start, e.end)
        if e.grace or key not in joined:
            result.append(e)
            if not e.grace:
                joined[key] = e
        else:
            joined[key].notes.extend(e.notes)
    return result


def split_at_bars(events: list[Event], starts: list[int], ends: list[int]) -> list[list[Event]]:
    """Give each bar its events. The ones that last longer are tied to the next bar."""
    bars: list[list[Event]] = [[] for _ in starts]
    k = 0
    for e in sorted(events, key=lambda e: e.start):
        while k + 1 < len(starts) and e.start >= starts[k + 1]:
            k += 1
        i, start = k, e.start
        while True:
            end = min(e.end, ends[i])
            last = end >= e.end or i + 1 == len(starts)
            bars[i].append(
                Event(start, max(end, start), e.notes, e.voice, e.grace, tied_before=start > e.start, tied_after=not last)
            )
            if last:
                break
            i, start = i + 1, end
    return bars


def assign_voices(events: list[Event], taken: set | None = None) -> dict[int, list[Event]]:
    """Put the events of a bar into voices in which nothing overlaps, close to the predicted ones.

    Uses as few voices as possible. The voices in `taken` are avoided.
    """
    voices: dict[int, list[Event]] = {}
    end: dict[int, int] = {}
    taken = taken or set()
    plain = [e for e in events if not e.grace]
    for e in sorted(plain, key=lambda e: (e.start, not e.tied_before)):
        free = [v for v in voices if end[v] <= e.start]
        if free:
            v = min(free, key=lambda v: (abs(v - e.voice), -v))
        else:
            new = (v for v in range(1, 1 + len(plain) + len(taken) + 16) if v not in voices and v not in taken)
            v = min(new, key=lambda v: (abs(v - e.voice), -v))
        voices.setdefault(v, []).append(e)
        end[v] = e.end
    # A grace note goes to the voice of a note that starts at the same time, or to a free voice
    for e in reversed([e for e in events if e.grace]):
        hosts = [v for v, fs in voices.items() if any(f.start == e.start and not f.grace for f in fs)]
        free = [v for v, fs in voices.items() if not any(f.start < e.start < f.end for f in fs)]
        new = [v for v in range(1, len(voices) + len(taken) + 2) if v not in voices and v not in taken]
        v = min(hosts or free or new, key=lambda v: abs(v - e.voice))
        inside = voices.setdefault(v, [])
        inside.insert(next((i for i, f in enumerate(inside) if f.start >= e.start), len(inside)), e)
    return voices


def note_symbols(start: int, end: int, bar_start: int) -> list[int]:
    """Lengths of the tied symbols that show a note. Most of the time there is only one."""
    length = end - start
    if length in PLAIN or length in TRIPLET:
        return [length]
    # Cut at the next beat, then after the last full beat
    beat = QUARTER - (start - bar_start) % QUARTER
    if beat < length:
        return note_symbols(start, start + beat, bar_start) + note_symbols(start + beat, end, bar_start)
    beats = length // QUARTER * QUARTER
    if beats and beats < length:
        whole = next(x for x in sorted(PLAIN, reverse=True) if x <= beats)
        return [whole] + note_symbols(start + whole, end, bar_start)
    for x in sorted(PLAIN | TRIPLET, reverse=True):
        # What is left must be on the same grid, to be written as well
        if x < length and ((length - x) in PLAIN | TRIPLET or length % FINEST == 0 and x % FINEST == 0):
            return [x] + note_symbols(start + x, end, bar_start)
    return [length]  # music21 finds a way to write it


def rest_symbols(start: int, end: int, compound: bool) -> list[int]:
    """Lengths of the rests that fill a gap, so that each beat stays visible. `start` is from the bar line."""
    result = []
    beat = QUARTER * 3 // 2 if compound else QUARTER
    while start < end:
        place = start % beat
        if place == 0 and end - start >= beat:
            # One or several full beats
            longer = [x for x in (4 * beat, 2 * beat) if start % x == 0 and start + x <= end and x in PLAIN]
            length = longer[0] if longer else beat
        else:
            stop = min(end, start - place + beat)
            if start % SHORTEST == 0 and stop % SHORTEST == 0:
                sizes = [QUARTER, EIGHTH, SIXTEENTH, SIXTEENTH // 2, SHORTEST]
            else:
                sizes = [QUARTER * 2 // 3, QUARTER // 3, QUARTER // 6, QUARTER // 12]
            sizes = [x for x in sizes if start + x <= stop and (place % x == 0 or x == QUARTER // 3 and place % (x // 2) == 0)]
            if not sizes:
                result += note_symbols(start, stop, 0)
                start = stop
                continue
            length = sizes[0]
        result.append(length)
        start += length
    return result


def beat_length(numerator: int, denominator: int) -> tuple[int, bool]:
    """Length of the groups of beamed notes, and whether the beats are made of three eighth notes."""
    unit = 4 * QUARTER // denominator
    if numerator % 3 == 0 and denominator >= 8:
        return 3 * unit, denominator == 8 and numerator > 3
    return max(unit, QUARTER), False


def make_beams(elements: list, bar: int, group: int) -> list[list]:
    """Join the short notes of each beat with beams, and return the groups.

    `elements` holds the (start, element) pairs of a voice, with times from the bar line.
    """
    groups, current, place = [], [], None
    straight = [(s, e) for s, e in elements if not e.duration.isGrace]
    only_eighths = {}
    for start, e in straight:
        half = start // (2 * QUARTER)
        plain_eighth = e.duration.type in ("eighth", "quarter", "half") and not e.duration.tuplets and not e.duration.dots
        only_eighths[half] = only_eighths.get(half, True) and plain_eighth
    for start, e in straight:
        flags = 0 if e.isRest else FLAGS.get(e.duration.type, 0)
        half = start // (2 * QUARTER)
        # Eighth notes are joined over two beats in 2/4 and 4/4
        wide = group == QUARTER and bar % (2 * QUARTER) == 0 and only_eighths[half]
        here = ("half", half) if wide else ("beat", start // group)
        if not flags or here != place:
            if len(current) > 1:
                groups.append(current)
            current = []
        if flags:
            current.append((flags, e))
        place = here
    if len(current) > 1:
        groups.append(current)

    for members in groups:
        flags = [f for f, _ in members]
        for i, (count, e) in enumerate(members):
            beams = beam.Beams()
            for level in range(1, count + 1):
                before = i > 0 and flags[i - 1] >= level
                after = i + 1 < len(flags) and flags[i + 1] >= level
                if before or after:
                    beams.append("continue" if before and after else "stop" if before else "start")
                else:
                    beams.append("partial", "right" if i == 0 else "left")
            e.beams = beams
    return [[e for _, e in members] for members in groups]


def mark_triplets(elements: list) -> None:
    """Show where each group of triplets starts and ends."""
    group = []
    for start, e in elements:
        if e.duration.isGrace:
            continue
        if not e.duration.tuplets:
            group = []
            continue
        group.append(e)
        end = start + to_steps(e.duration.quarterLength)
        if end % SIXTEENTH == 0:  # back on the normal grid
            beamed = all(not x.isRest and x.beams.beamsList for x in group)
            for i, x in enumerate(group):
                t = x.duration.tuplets[0]
                t.type = "startStop" if len(group) == 1 else {0: "start", len(group) - 1: "stop"}.get(i)
                t.bracket = not beamed
            group = []


def choose_clefs(bars: list[list[Event]], first: str) -> list[str]:
    """Choose the clef of each bar, to avoid many ledger lines. The staff starts with the clef `first`."""
    names = ("treble", "bass")
    total = [0 if name == first else CLEF_CHANGE_COST for name in names]
    origin = []
    for events in bars:
        places = [n.pitch.diatonicNoteNum for e in events for n in e.notes]
        # The second ledger line is 8 steps away from the middle line. Up to there, notes are easy to read.
        cost = [sum(max(0, abs(p - MIDDLE_LINE[name]) - 8) for p in places) for name in names]
        best = [min((0, 1), key=lambda a: total[a] + (CLEF_CHANGE_COST if a != b else 0)) for b in (0, 1)]
        total = [total[best[b]] + (CLEF_CHANGE_COST if best[b] != b else 0) + cost[b] for b in (0, 1)]
        origin.append(best)
    state = min((0, 1), key=lambda a: (total[a], names[a] != first))
    result = []
    for best in reversed(origin):
        result.append(names[state])
        state = best[state]
    return result[::-1]


def choose_stems(groups: list[list], middle: int, single_voice: bool) -> None:
    """Give one direction to the notes of each beam or chord.

    If the staff has only one voice, the note that is the furthest from the middle line decides.
    Otherwise the directions tell the voices apart, and the most common prediction is kept.
    """
    for elements in groups:
        notes = [n for e in elements for n in (e.notes if e.isChord else (e,))]
        predicted = Counter(n.stemDirection for n in notes if n.stemDirection in ("up", "down"))
        if single_voice or not predicted:
            furthest = max((n.pitch.diatonicNoteNum - middle for n in notes), key=lambda d: (abs(d), d))
            direction = "down" if furthest >= 0 else "up"
        else:
            direction = predicted.most_common(1)[0][0]
        for e in elements:
            e.stemDirection = direction
            for n in e.notes if e.isChord else ():
                n.stemDirection = direction


def show_accidentals(elements: list, sharps: int) -> None:
    """Show an accidental if a note is not what the key or the bar say, and hide the other ones."""
    altered = {s: 1 for s in SHARPS[:sharps]} if sharps > 0 else {s: -1 for s in SHARPS[::-1][:-sharps]}
    current = {}
    for _, e in sorted(elements, key=lambda x: (x[0], not x[1].duration.isGrace)):
        for n in e.notes if e.isChord else (e,):
            p = n.pitch
            alter = int(p.alter)
            place = (p.step, p.octave)
            # The accidental of a tied note is in the bar where it starts
            tied = n.tie is not None and n.tie.type in ("stop", "continue")
            show = alter != current.get(place, altered.get(p.step, 0)) and not tied
            if not tied:
                current[place] = alter
            if p.accidental is None and show:
                p.accidental = pitch.Accidental("natural")
            if p.accidental is not None:
                p.accidental.displayStatus = show


def make_element(event: Event, length: int, first: bool, last: bool):
    """Create the music21 note or chord for one symbol of an event."""
    notes = event.notes
    if event.tied_before or not first:  # the same notes are used for the previous symbol
        notes = [_copy_note(n) for n in notes]
    before, after = event.tied_before or not first, event.tied_after or not last
    for n in notes:
        if before or after:
            n.tie = tie.Tie("continue" if before and after else "stop" if before else "start")
    element = notes[0]
    if len(notes) > 1:
        element = chord.Chord(sorted(notes, key=lambda n: n.pitch.diatonicNoteNum))
    if not event.grace:
        element.duration = duration.Duration(to_quarters(length))
        if len(notes) > 1:
            for n in notes:
                n.duration = element.duration
    if len(notes) > 1 and not before:
        # A mark belongs to the whole chord, if at least half of the notes have it
        for kind in ("expressions", "articulations"):
            marks = [x for n in notes for x in getattr(n, kind)]
            count = Counter(type(x) for x in marks)
            kept = {type(x): x for x in marks if 2 * count[type(x)] >= len(notes)}
            setattr(element, kind, list(kept.values()))
            for n in notes:
                setattr(n, kind, [])
    return element


def _copy_note(n: note.Note) -> note.Note:
    new = note.Note(pitch.Pitch(n.pitch.nameWithOctave))
    new.stemDirection = n.stemDirection
    return new


def fill_voice(events: list[Event], start: int, end: int, compound: bool, visible: bool) -> list[tuple]:
    """Turn the events of a voice into symbols, with rests in between.

    Returns the pairs of a place (from the bar line) and a music21 object.
    """
    elements, now = [], start

    def rests(until):
        place = now
        for length in rest_symbols(now - start, until - start, compound):
            r = note.Rest()
            r.duration = duration.Duration(to_quarters(length))
            r.style.hideObjectOnPrint = not visible
            elements.append((place - start, r))
            place += length

    for e in events:
        if e.start > now:
            rests(e.start)
            now = e.start
        if e.grace:
            elements.append((now - start, make_element(e, 0, True, True)))
            continue
        symbols = note_symbols(e.start, e.end, start)
        for i, length in enumerate(symbols):
            elements.append((now - start, make_element(e, length, i == 0, i + 1 == len(symbols))))
            now += length
    if now < end:
        rests(end)
    return elements


def full_bar_rest(length: int) -> note.Rest:
    r = note.Rest()
    r.duration = duration.Duration(to_quarters(length))
    r.fullMeasure = True
    return r


def lay_out_staff(
    events: list[Event], measures: list[stream.Measure], starts, ends, signatures, keys, first_clef: str, voices_above: list[int]
) -> list[int]:
    """Write the events of a staff into its measures, which must not hold notes yet.

    `starts` and `ends` are the times of the bars, `signatures` and `keys` their time signature
    (numerator, denominator) and number of sharps. `voices_above` is the last voice number used
    by the staff above in each bar, and the function returns the same for this staff.
    """
    bars = split_at_bars(make_chords(events), starts, ends)
    clefs = choose_clefs(bars, first_clef)
    last_voices = []
    for k, m in enumerate(measures):
        start, end = starts[k], ends[k]
        if k == 0 or clefs[k] != clefs[k - 1]:
            m.insert(0, clef.TrebleClef() if clefs[k] == "treble" else clef.BassClef())
        group, compound = beat_length(*signatures[k])
        voices = assign_voices(bars[k])
        written = []
        for number, v in enumerate(sorted(voices)):
            elements = fill_voice(voices[v], start, end, compound, visible=number == 0)
            beamed = make_beams(elements, end - start, group)
            mark_triplets(elements)
            inside = {id(e) for g in beamed for e in g}
            others = [[e] for _, e in elements if not e.isRest and id(e) not in inside]
            choose_stems(beamed + others, MIDDLE_LINE[clefs[k]], len(voices) == 1)
            written.append(elements)
        if not written:
            written = [[(0, full_bar_rest(end - start))]]
        show_accidentals([x for elements in written for x in elements if not x[1].isRest], keys[k])
        for number, elements in enumerate(written):
            voice = stream.Voice(id=str(voices_above[k] + number + 1))
            for place, e in elements:
                voice.coreInsert(to_quarters(place), e)
            voice.coreElementsChanged()
            m.insert(0, voice)
        last_voices.append(max(voices_above[k] + len(written), VOICES_PER_STAFF))
    return last_voices


def write_tempo(part: stream.Part, times, starts, played: list, tempo_map: bool = False) -> None:
    """Write the average tempo of the performance at the start of a part.

    Parameters
    ----------
    part : stream.Part
    times, starts : np.ndarray
        Written time of each note and of each bar line, in quarter notes.
    played : list
        The performed notes, with a `start` in seconds, in the same order as `times`.
    tempo_map : bool
        Also give each bar its own tempo. It is heard but not shown, so that the score sounds
        like the performance.
    """
    n = min(len(times), len(played))
    seconds = np.array([p.start for p in played[:n]])
    written = np.asarray(times[:n])
    # Seconds between notes that are a few beats apart. The median ignores the pauses.
    later = np.minimum(np.searchsorted(written, written + 4 - 1e-3), n - 1)
    beats, passed = written[later] - written, seconds[later] - seconds
    known = (beats > 0) & (passed > 0.05)
    if not known.any():
        return
    speed = 60 * float(np.median(beats[known] / passed[known]))
    measures = list(part.getElementsByClass("Measure"))
    signature = measures[0].timeSignature
    compound = signature is not None and beat_length(signature.numerator, signature.denominator)[1]
    unit = duration.Duration(1.5 if compound else 1.0)
    average = tempo.MetronomeMark(number=max(1, round(speed / unit.quarterLength)), referent=unit)
    measures[0].insert(0, average)
    if not tempo_map:
        return

    places, first = np.unique(np.round(written, 4), return_index=True)
    moments = np.maximum.accumulate(seconds[first])
    at_bar = np.interp(np.append(starts, places[-1]), places, moments)
    ends = np.append(starts[1:], places[-1])
    for k, m in enumerate(measures):
        length = min(ends[k], places[-1]) - starts[k]
        passed = at_bar[k + 1] - at_bar[k]
        if length <= 0 or passed <= 0:
            continue
        speed = round(float(np.clip(60 * length / passed, 10, 500)), 1)
        if k == 0:
            average.numberSounding = round(speed / unit.quarterLength, 1)
        else:
            mark = tempo.MetronomeMark(number=speed)
            mark.numberImplicit = True
            m.insert(0, mark)
