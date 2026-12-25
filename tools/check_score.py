"""Check how clean a written MusicXML file is, which the measures of the paper do not see.

    python tools/check_score.py song.musicxml
    python tools/check_score.py song.musicxml --render local/pages/song --pages 1-2

Works directly on the MusicXML, so it also applies to scores written by other programs.
Rendering needs `pip install verovio resvg-py`.
"""
import argparse
import json
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SHARPS, FLATS = "FCGDAEB", "BEADGCF"
ACCIDENTALS = {"sharp": 1, "flat": -1, "natural": 0, "double-sharp": 2, "sharp-sharp": 2, "flat-flat": -2}


def read_measures(path):
    """Yield the content of each bar of each part, with positions in quarter notes."""
    root = ET.parse(path).getroot()
    for part_index, part in enumerate(root.findall("part")):
        divisions, bar, fifths = 1, None, 0
        for measure in part.findall("measure"):
            time, last, longest = 0.0, 0.0, 0.0
            notes, signature = [], None
            for e in measure:
                if e.tag == "attributes":
                    divisions = int(e.findtext("divisions", divisions))
                    if e.find("time") is not None:
                        signature = f"{e.findtext('time/beats')}/{e.findtext('time/beat-type')}"
                        bar = 4 * int(e.findtext("time/beats")) / int(e.findtext("time/beat-type"))
                    fifths = int(e.findtext("key/fifths", fifths))
                elif e.tag in ("backup", "forward"):
                    step = float(e.findtext("duration")) / divisions
                    time += -step if e.tag == "backup" else step
                elif e.tag == "note":
                    grace = e.find("grace") is not None
                    length = 0.0 if grace else float(e.findtext("duration", "0")) / divisions
                    start = last if e.find("chord") is not None else time
                    if e.find("chord") is None:
                        last = time
                        time += length
                    notes.append(
                        {
                            "start": start,
                            "length": length,
                            "grace": grace,
                            "rest": e.find("rest") is not None,
                            "voice": e.findtext("voice", "1"),
                            "staff": e.findtext("staff", "1"),
                            "step": e.findtext("pitch/step"),
                            "octave": e.findtext("pitch/octave"),
                            "alter": int(float(e.findtext("pitch/alter", "0"))),
                            "shown": e.findtext("accidental"),
                            "tied": any(t.get("type") == "stop" for t in e.findall("tie")),
                            "beam": e.find("beam") is not None or e.find("chord") is not None,
                            "flags": e.findtext("type") in ("eighth", "16th", "32nd", "64th", "128th"),
                        }
                    )
                longest = max(longest, time)
            yield {
                "part": part_index,
                "number": measure.get("number"),
                # A pickup is shorter than the other bars, and is marked as such
                "bar": longest if measure.get("implicit") == "yes" else bar,
                "signature": signature,
                "fifths": fifths,
                "length": longest,
                "notes": notes,
            }


def check_accidentals(measure):
    """Count accidentals that are shown for nothing, and those that a reader would miss."""
    useless = missing = 0
    for staff in {n["staff"] for n in measure["notes"]}:
        names = SHARPS[: measure["fifths"]] if measure["fifths"] > 0 else FLATS[: -measure["fifths"]]
        in_key = {s: (1 if measure["fifths"] > 0 else -1) for s in names}
        state = {}
        notes = [n for n in measure["notes"] if n["staff"] == staff and n["step"] and not n["tied"]]
        for n in sorted(notes, key=lambda n: (n["start"], not n["grace"])):
            place = (n["step"], n["octave"])
            expected = state.get(place, in_key.get(n["step"], 0))
            if n["shown"] and n["alter"] == expected:
                useless += 1
            elif not n["shown"] and n["alter"] != expected:
                missing += 1
            state[place] = n["alter"]
    return useless, missing


def missing_beams(measure):
    """Count short notes with a flag although the note next to it in the same beat has one too."""
    count = 0
    for voice in {n["voice"] for n in measure["notes"]}:
        notes = [n for n in measure["notes"] if n["voice"] == voice and not n["grace"]]
        starts = sorted({n["start"]: n for n in reversed(notes)}.values(), key=lambda n: n["start"])
        for a, b in zip(starts, starts[1:]):
            short = all(n["step"] and n["flags"] for n in (a, b))
            if short and not a["beam"] and int(a["start"] + 1e-6) == int(b["start"] + 1e-6):
                count += 1
    return count


def check_score(path):
    """Count the problems of a MusicXML file."""
    c = Counter()
    signatures = Counter()
    current = {}
    for m in read_measures(path):
        c["bars"] += 1
        c["notes"] += sum(n["step"] is not None for n in m["notes"])
        if m["signature"]:
            if current.get(m["part"]) not in (None, m["signature"]):
                c["signature changes"] += 1
            current[m["part"]] = m["signature"]
        signatures[current.get(m["part"], "none")] += 1
        if m["bar"]:
            c["bars too long"] += m["length"] > m["bar"] + 1e-3
            c["bars too short"] += m["length"] < m["bar"] - 1e-3
        for voice in {n["voice"] for n in m["notes"]}:
            end, gap, overlap = 0.0, False, False
            seen = set()
            for n in sorted((n for n in m["notes"] if n["voice"] == voice and not n["grace"]), key=lambda n: n["start"]):
                if (n["start"], n["length"]) in seen:
                    continue
                seen.add((n["start"], n["length"]))
                gap |= n["start"] > end + 1e-3
                overlap |= n["start"] < end - 1e-3
                end = max(end, n["start"] + n["length"])
            c["voices"] += 1
            c["voices with missing rests"] += gap or bool(m["bar"] and end < m["bar"] - 1e-3)
            c["voices with overlaps"] += overlap
        useless, missing = check_accidentals(m)
        c["useless accidentals"] += useless
        c["missing accidentals"] += missing
        c["notes without a beam"] += missing_beams(m)
    keys = (
        "notes", "bars", "bars too long", "bars too short", "signature changes", "voices",
        "voices with missing rests", "voices with overlaps", "useless accidentals", "missing accidentals",
        "notes without a beam",
    )  # fmt: skip
    return {**{k: int(c[k]) for k in keys}, "signatures": dict(signatures.most_common(6))}


def render(path, output, pages="1-1", width=1400):
    """Draw pages of a score as PNG images, to look at the result."""
    import resvg_py
    import verovio

    tk = verovio.toolkit()
    tk.setOptions({"pageWidth": 2100, "pageHeight": 2970, "scale": 45, "breaks": "auto", "footer": "none"})
    if not tk.loadFile(str(path)):
        raise ValueError(f"{path} could not be drawn")
    first, last = map(int, pages.split("-")) if "-" in pages else (int(pages), int(pages))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = []
    for page in range(first, min(last, tk.getPageCount()) + 1):
        image = resvg_py.svg_to_bytes(svg_string=tk.renderToSVG(page), width=width, background="white")
        files.append(output.with_name(f"{output.name}_{page}.png"))
        files[-1].write_bytes(bytes(image))
    return files


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("score")
    parser.add_argument("--render", help="start of the name of the images to write")
    parser.add_argument("--pages", default="1-1")
    args = parser.parse_args()
    print(json.dumps(check_score(args.score), indent=1))
    if args.render:
        print("\n".join(map(str, render(args.score, args.render, args.pages))))
