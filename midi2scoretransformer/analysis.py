"""Find the bars, the time signatures and the key of a score from its notes.

The model often gives the notes the right rhythm, but draws the bar lines at the wrong places, for
example every three quarters in a piece in 4/4. It also misses the key by one accidental, or writes
seven flats instead of five sharps. The notes themselves tell more: music repeats itself from one
bar to the next, and the right key needs few accidentals.

The notes never move in time here, only the bar lines do. The weights below were fitted on the
classical scores that come with music21. All times are in quarter notes.
"""
from fractions import Fraction

import numpy as np

STEP = 12  # time steps in a quarter note for the comparison of the music with itself
WINDOW = 20  # the music is compared over this many quarters on each side
BINARY, TERNARY = 0, 1
METRES = {1: BINARY, 2: BINARY, 4: BINARY, 8: BINARY, 1.5: TERNARY, 3: TERNARY, 6: TERNARY}

# How much more the music repeats after 4 quarters than after 3, and after 8 than after 6, for
# its pitches, its rhythm and its low notes. The last weight is a constant.
METRE_WEIGHTS = np.array([[-6.8, -28.1, -12.6], [-1.8, -24.1, -6.1]])
METRE_CONSTANT = -0.9
# What the first beat of a bar is made of: number of notes, any note at all, low note, long
# note, change of harmony compared with the last two quarters, and with the last one.
DOWNBEAT_WEIGHTS = np.array([0.16, -0.64, 0.19, 1.31, 0.82, 0.48])

# 3/4 or 6/8: among the notes on the second quarter, in the middle of the bar and on the third
# quarter, the share of the ones in the middle that means 6/8. Long notes count more.
COMPOUND = 0.37
COMPOUND_LONG = 0.3  # for 12/8, which is more common than 3/2 and 6/4

TRUST = 0.5  # weight of the metre chosen by the model
CHANGE_COST = 40.0  # to leave the metre of the model, or to change the metre
BAR_LINE_TRUST = 1.5  # weight of a bar line drawn by the model
ODD_BAR_COST = 4.0  # for a bar that does not have the usual length
CUT_BEAT_COST = 2.0  # if this bar ends in the middle of a beat

# How well each note fits into a major key, from its first note, in semitones. The raised seventh
# note of the minor key with the same signature counts for one half.
KEY_NOTES = np.array([1, 0, 1, 0, 1, 1, 0, 1, 0.5, 1, 0, 1])
KEY_CHANGE_COST = 80.0
KEY_TRUST = 0.01  # the model only decides between keys that fit equally well


def read_bars(offset, downbeat):
    """Turn the predicted values into the time of each note and of each bar line.

    Parameters
    ----------
    offset : np.ndarray
        Position of each note in its bar.
    downbeat : np.ndarray
        For the first note of a bar, the length of the previous bar. Negative for other notes.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The time of each note, and the time of each bar line. The last bar line is the end of the
        piece, so that there is one more bar line than bars.
    """
    n = len(offset)
    starts, times = [0.0], np.empty(n)
    for i in range(n):
        if i > 0 and downbeat[i] > 0:
            # Two notes in a row can claim to open the bar: the second one is right if it is not later
            next_opens = i + 1 < n and downbeat[i + 1] >= 0 and offset[i - 1] != 0 and offset[i + 1] <= offset[i]
            if not next_opens:
                starts.append(starts[-1] + downbeat[i])
        times[i] = starts[-1] + offset[i]
    # Nothing tells the length of the last bar: it is like the one before
    length = starts[-1] - starts[-2] if len(starts) > 1 and starts[-1] - starts[-2] >= 1 else 4.0
    lines = starts + [starts[-1] + length]
    while lines[-1] <= times.max() + 1e-3:
        lines.append(lines[-1] + length)
    return times, np.array(lines)


def find_bar(times, lines):
    """Number of the bar of each time, from 0."""
    return np.clip(np.searchsorted(lines, times + 1e-3, side="right") - 1, 0, len(lines) - 2)


def _local_repetition(x, lag, window):
    """Similarity of the rows of `x` with the rows `lag` later, around each row."""
    n = len(x)
    if n <= lag:
        return np.zeros(n)
    a, b = x[: n - lag], x[lag:]

    def around(v):
        c = np.concatenate([[0.0], np.cumsum(v), np.full(lag, v.sum())])
        i = np.arange(n)
        return c[np.minimum(i + window, n)] - c[np.maximum(i - window, 0)]

    return around((a * b).sum(1)) / np.sqrt(around((a * a).sum(1)) * around((b * b).sum(1)) + 1e-9)


def metre_evidence(times, pitch, duration):
    """For each quarter, how much the music sounds ternary (positive) or binary (negative)."""
    steps = np.round(times * STEP).astype(int)
    n = steps.max() + STEP
    pitches, rhythm, bass = np.zeros((n, 12)), np.zeros((n, 1)), np.zeros((n, 1))
    weight = 0.5 + np.minimum(duration, 2)
    np.add.at(pitches, (steps, pitch % 12), weight)
    np.add.at(rhythm, (steps, 0), weight)
    places, lowest = _lowest_notes(steps, pitch)
    # A low note stands out from the ones around it
    bass[places, 0] = np.maximum(_moving_average(lowest, 6) - lowest, 0) / 12

    evidence = np.full(n, METRE_CONSTANT)
    for k, x in enumerate((pitches, rhythm, bass)):
        x = x + np.pad(x[1:], ((0, 1), (0, 0))) + np.pad(x[:-1], ((1, 0), (0, 0)))  # allow small shifts
        after = {q: _local_repetition(x, q * STEP, WINDOW * STEP) for q in (3, 4, 6, 8)}
        evidence += METRE_WEIGHTS[0, k] * (after[4] - after[3]) + METRE_WEIGHTS[1, k] * (after[8] - after[6])
    return evidence[::STEP]


def _lowest_notes(places, pitch):
    order = np.lexsort((pitch, places))
    unique, first = np.unique(places[order], return_index=True)
    return unique, pitch[order][first].astype(float)


def _moving_average(x, half):
    c = np.concatenate([[0.0], np.cumsum(x)])
    i = np.arange(len(x))
    low, high = np.maximum(i - half, 0), np.minimum(i + half + 1, len(x))
    return (c[high] - c[low]) / (high - low)


def choose_metres(evidence, model):
    """Choose between binary and ternary bars for each quarter, with as few changes as needed.

    `model` holds the metre that the model chose for each quarter, or -1 if it is none of them.
    """
    n = len(evidence)
    gain = np.clip(np.stack([-evidence, evidence], 1) / 2, -2, 2)
    for metre in (BINARY, TERNARY):
        gain[(model >= 0) & (model != metre), metre] -= TRUST
    total, origin = np.zeros(2), np.zeros((n, 2), int)
    for i in range(n):
        if i:
            follows = model[i] != model[i - 1]
            cost = np.array([[0 if a == b else CHANGE_COST for b in range(2)] for a in range(2)])
            if follows and model[i] >= 0 and model[i - 1] >= 0:
                # The model changes the metre here, so that it costs nothing to do the same
                cost[model[i - 1], model[i]] = 0
            through = total[:, None] - cost
            origin[i] = through.argmax(0)
            total = through.max(0)
        elif model[0] >= 0:
            total[1 - model[0]] -= CHANGE_COST
        total = total + gain[i]
    chosen = np.empty(n, int)
    chosen[-1] = total.argmax()
    for i in range(n - 1, 0, -1):
        chosen[i - 1] = origin[i, chosen[i]]
    return chosen


def downbeat_strength(places, times, pitch, duration):
    """How much each of the `places` sounds like the first beat of a bar, compared with its neighbours."""
    n = len(places)
    index = np.clip(np.searchsorted(places, times + 1e-4, side="right") - 1, 0, n - 1)
    on_place = np.abs(places[index] - times) < 1e-3
    notes, longest = np.zeros(n), np.zeros(n)
    np.add.at(notes, index[on_place], 1)
    np.maximum.at(longest, index[on_place], np.minimum(duration[on_place], 4))
    bass = np.zeros(n)
    if on_place.any():
        found, lowest = _lowest_notes(index[on_place], pitch[on_place])
        bass[found] = np.clip((_moving_average(lowest, 4) - lowest) / 12, -1.5, 1.5)

    sounding = np.zeros((n + 1, 12))
    last = np.searchsorted(places, times + np.minimum(duration, 4) - 1e-4)
    np.add.at(sounding, (index, pitch % 12), 1)
    np.add.at(sounding, (np.maximum(last, index + 1), pitch % 12), -1)
    c = np.concatenate([np.zeros((1, 12)), np.cumsum(np.cumsum(sounding[:-1], 0), 0)])

    def harmony_change(width):
        i = np.arange(n)
        before = c[i] - c[np.maximum(i - width, 0)]
        after = c[np.minimum(i + width, n)] - c[i]
        return 1 - (before * after).sum(1) / np.sqrt((before**2).sum(1) * (after**2).sum(1) + 1e-9)

    parts = [np.log1p(notes), notes > 0, bass, np.log1p(longest), harmony_change(4), harmony_change(2)]
    strength = np.stack(parts, 1) @ DOWNBEAT_WEIGHTS
    return strength - _moving_average(strength, 16)


def find_bars(times, lines, pitch, duration, grace):
    """Move the bar lines of the model where the music asks for it.

    Parameters
    ----------
    times, lines : np.ndarray
        Time of each note and of each bar line, from `read_bars`.
    pitch, duration, grace : np.ndarray
        Values of each note.

    Returns
    -------
    np.ndarray
        The time of each bar line, with the one at the end.
    """
    plain = ~grace.astype(bool)
    if len(lines) < 4 or not plain.any():
        return lines
    end = times.max()
    lengths = np.diff(lines)
    pitch = pitch.astype(int)

    evidence = metre_evidence(times[plain], pitch[plain], duration[plain])
    bar = find_bar(np.arange(len(evidence)), lines)
    metre = np.array([METRES.get(round(float(x), 3), -1) for x in lengths])
    chosen = choose_metres(evidence, metre[bar])
    target = _usual_lengths(lengths, metre, chosen, bar)

    # A bar line can be placed every half quarter from the ones of the model
    places = np.unique(np.concatenate([np.round(np.arange(s, s + x - 1e-3, 0.5), 5) for s, x in zip(lines, lengths)]))
    places = places[places <= end + 1e-3]
    strength = downbeat_strength(places, times[plain], pitch[plain], duration[plain])
    quarter = np.minimum(places.astype(int), len(target) - 1)
    of_model = np.isin(np.round(places, 3), np.round(lines, 3))
    kept = np.abs(lengths[find_bar(places, lines)] - target[quarter]) < 1e-3
    strength = strength + BAR_LINE_TRUST * (of_model & kept)
    return _best_bar_lines(places, strength, target[quarter], end)


def _usual_lengths(lengths, metre, chosen, bar):
    """The length that the bars should have, for each quarter."""
    # Bars of the model with the right metre keep their length, and so do steady bars in 9/8 or 5/4
    right = metre[bar] == chosen
    for k in np.flatnonzero(metre < 0):
        right[bar == k] = _is_steady(lengths, k)
    target = lengths[bar]
    edges = np.flatnonzero(np.diff(chosen)) + 1
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(chosen)]):
        known = right[a:b]
        if known.mean() >= 0.25:  # the other bars get the most common length
            values, counts = np.unique(target[a:b][known], return_counts=True)
            usual = values[counts.argmax()]
        elif chosen[a] == TERNARY:
            usual = 3
        else:
            usual = 2 if np.median(lengths[bar[a] : bar[b - 1] + 1]) <= 2 else 4
        target[a:b][~known] = usual
    return target


def _is_steady(lengths, k, bars=6):
    """Whether the bar `k` is one of many bars of the same length, such as in 9/8 or 5/4.

    Half of the bars of a short piece are enough.
    """
    same = np.abs(lengths - lengths[k]) < 1e-3
    first = last = k
    while first > 0 and same[first - 1]:
        first -= 1
    while last + 1 < len(same) and same[last + 1]:
        last += 1
    return last - first + 1 >= min(bars, len(lengths) / 2)


def _best_bar_lines(places, strength, target, end):
    """Bars of the usual length that start on the strongest places, with a few odd bars if needed."""
    n = len(places)
    total, origin = np.full(n, -np.inf), np.full(n, -1)
    total[0] = 0.0
    first = 0
    for i in range(1, n):
        while places[i] - places[first] > 6 + 1e-3:
            first += 1
        length = places[i] - places[first:i]
        usual = np.abs(length - target[first:i]) < 1e-3
        # The first bar can be shorter than the others
        cost = np.where(usual, 0.0, ODD_BAR_COST + CUT_BEAT_COST * (np.abs(length - np.round(length)) > 1e-3))
        if first == 0 and length[0] < target[0]:
            cost[0] = 0.0
        through = total[first:i] - cost
        k = through.argmax()
        total[i], origin[i] = through[k] + strength[i], first + k
    # The last bar must reach the end of the music
    last = np.flatnonzero(end - places < target - 1e-3)
    i = last[total[last].argmax()]
    chosen = [i]
    while origin[i] >= 0:
        i = origin[i]
        chosen.append(i)
    return np.append(places[chosen[::-1]], places[chosen[0]] + target[chosen[0]])


def scale_note_values(factor, times, lines, pitch, duration, grace):
    """Write all notes twice as long (`factor` = 2) or twice as short (0.5).

    The bars keep their usual length, so that there are twice as many of them, or half as many.
    Returns the new times, bar lines and durations.
    """
    times, lines, duration = times * factor, lines * factor, duration * factor
    if factor == 2:
        # The bars are cut in two, but not a pickup
        usual = np.median(np.diff(lines)) / 2
        lengths = np.diff(lines)
        cut = lengths > usual + 1e-3
        lines = np.unique(np.concatenate([lines, (lines[:-1] + lengths / 2)[cut]]))
    elif factor == 0.5 and len(lines) > 4:
        # The bars are joined two by two. The first one stays alone if the others sound better so.
        plain = ~grace.astype(bool)
        strength = downbeat_strength(lines[:-1], times[plain], pitch[plain], duration[plain])
        first = int(strength[1::2].sum() - strength[0::2].sum() > ODD_BAR_COST)
        lines = np.unique(np.concatenate([lines[:1], lines[first:-1:2], lines[-1:]]))
    return times, lines, duration


def time_signature(length):
    """Numerator and denominator for a bar of `length` quarters, without looking at the notes."""
    for denominator in (4, 8, 16, 32):
        beats = Fraction(length).limit_denominator(96) * denominator / 4
        if beats.denominator == 1:
            break
    else:
        beats = Fraction(int(np.ceil(length * 8 - 1e-6)))  # cannot be written: a little longer
    if length in (4.5, 6):
        return int(length * 2), 8  # three or four beats of three eighth notes
    return int(beats), denominator


def find_time_signatures(times, lines, duration, grace):
    """Choose a time signature for each bar, from its length and from the place of the notes.

    Bars of three quarters are in 3/4 or in 6/8, bars of six quarters in 3/2, 6/4 or 12/8.
    """
    plain = ~grace.astype(bool)
    times, weight = times[plain], np.minimum(duration[plain], 3)
    bar = find_bar(times, lines)
    lengths = np.round(np.diff(lines), 5)
    place = times - lines[bar]
    signatures = [time_signature(float(x)) for x in lengths]

    def middle_share(inside, length, part):
        """Weight of the notes in the middle of each `part` of a bar, against the ones on its thirds."""
        inside = inside & (np.abs(lengths[bar] - length) < 1e-3)
        at = {q: weight[inside & (np.abs(place % part - q * part) < 1e-3)].sum() for q in (1 / 3, 1 / 2, 2 / 3)}
        return at[1 / 2] / max(sum(at.values()), 1e-9)

    # Bars of another length in between do not end a passage, unless they go on
    for length in (3.0, 6.0):
        of_length = np.flatnonzero(np.abs(lengths - length) < 1e-3)
        if not len(of_length):
            continue
        for passage in np.split(of_length, np.flatnonzero(np.diff(of_length) > 4) + 1):
            inside = (bar >= passage[0]) & (bar <= passage[-1])
            middle = middle_share(inside, length, 3)
            if middle > (COMPOUND if length == 3 else COMPOUND_LONG):
                signature = (6, 8) if length == 3 else (12, 8)
            elif length == 3:
                signature = (3, 4)
            else:
                signature = (6, 4) if middle_share(inside, length, 6) > COMPOUND else (3, 2)
            for k in passage:
                signatures[k] = signature
    return signatures


def alterations(pitch, accidental):
    """Alteration of each note in semitones, from the predicted classes.

    The classes 0 to 4 go from the double flat to the double sharp, 5 means no accidental. Black
    keys without a possible accidental get the most common one.
    """
    common = np.array([0, 1, 0, -1, 0, 0, 1, 0, 1, 0, -1, 0])[pitch % 12]
    alteration = np.where(accidental < 5, accidental - 2, common)
    return np.where(np.isnan(circle_of_fifths(pitch, alteration)), common, alteration)


def make_pitch(midi, alteration):
    """The music21 pitch for a MIDI pitch, written with an alteration in semitones."""
    from music21 import pitch

    natural = int(midi) - int(alteration)
    p = pitch.Pitch(step="C D EF G A B"[natural % 12], octave=natural // 12 - 1)
    if alteration:
        p.accidental = pitch.Accidental(int(alteration))
    return p


def circle_of_fifths(pitch, alteration):
    """Place of each written note on the circle of fifths: F is -1, C is 0, G is 1, F sharp is 6.

    The notes that sound the same, like F sharp and G flat, are 12 places apart. The place is NaN
    if a note can not be written with this alteration, like a D natural for the pitch 61.
    """
    natural = np.array([0, np.nan, 2, np.nan, 4, -1, np.nan, 1, np.nan, 3, np.nan, 5])
    return natural[(pitch - alteration) % 12] + 7 * alteration


def find_keys(times, lines, pitch, alteration, duration, grace, model):
    """Choose the key signature that needs the fewest accidentals, and spell the notes accordingly.

    Parameters
    ----------
    times, lines : np.ndarray
        Time of each note and of each bar line, with the one at the end.
    pitch, alteration, duration, grace : np.ndarray
        Values of each note. The alteration is in semitones.
    model : np.ndarray
        Number of sharps (flats, if negative) that the model chose for each note.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The number of sharps of each bar, and the alteration of each note.
    """
    n = int(times.max()) + 1
    weight = np.where(grace.astype(bool), 0.25, 0.25 + np.minimum(duration, 2))
    notes = np.zeros((n, 12))
    np.add.at(notes, (times.astype(int), pitch % 12), weight)
    # Twelve keys that sound different, from 5 flats to 6 sharps
    fits = np.array([[KEY_NOTES[(p - 7 * k) % 12] for p in range(12)] for k in range(-5, 7)])
    gain = -(notes @ (1 - fits).T)
    first = np.minimum(np.searchsorted(times, np.arange(n)), len(times) - 1)
    gain[np.arange(n), (model[first] + 5) % 12] += KEY_TRUST * notes.sum(1)

    total, origin = np.zeros(12), np.zeros((n, 12), int)
    for i in range(n):
        best = total.argmax()
        stays = total >= total[best] - KEY_CHANGE_COST
        origin[i] = np.where(stays, np.arange(12), best)
        total = np.where(stays, total, total[best] - KEY_CHANGE_COST) + gain[i]
    quarters = np.empty(n, int)
    quarters[-1] = total.argmax()
    for i in range(n - 1, 0, -1):
        quarters[i - 1] = origin[i, quarters[i]]

    # The key changes at bar lines
    first = np.minimum(lines[:-1].astype(int), n - 1)
    last = np.minimum(np.ceil(lines[1:]).astype(int), n)
    keys = np.array([np.bincount(quarters[a : max(b, a + 1)]).argmax() - 5 for a, b in zip(first, last)])

    # Sharps or flats: the ones that the notes are already written with
    alteration = alteration.copy()
    bar = find_bar(times, lines)
    place = circle_of_fifths(pitch, alteration)
    edges = np.flatnonzero(np.diff(keys)) + 1
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(keys)]):
        inside = (bar >= a) & (bar < b) & ~np.isnan(place)
        if not inside.any():
            continue
        # The notes of a key are around the third one on the circle, like D in C major
        written = place[inside].mean() - 2
        keys[a:b] = min((k for k in (keys[a] - 12, keys[a], keys[a] + 12) if abs(k) <= 7), key=lambda k: abs(k - written))
        shift = 12 * round((keys[a] - written) / 12)
        if shift:
            new = np.floor((place[inside] + shift + 1) / 7).astype(int)
            alteration[inside] = np.where(np.abs(new) <= 2, new, alteration[inside])
    return keys, alteration
