"""Compare a written score with the real sheet music, with the two measures used in the paper.

MUSTER is a set of C++ programs started by a shell script. They are started directly from
Python here, so that the evaluation also runs on Windows. Compile them once with:

    python tools/scoring.py --compile
"""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MUSTER_PROGRAMS = {
    "MusicXMLToFmt3x": "MusicXMLToFmt3x_v170104",
    "Fmt3xToSpr": "Fmt3xToSpr_v220118",
    "MusicXMLToHMM": "MusicXMLToHMM_v170104",
    "ScorePerfmMatcher": "ScorePerfmMatcher_v170503",
    "ErrorDetection": "ErrorDetection_v170503",
    "RealignmentMOHMM": "RealignmentMOHMM_v190326",
    "ScoreMatchEvaluation_VoicePlus": "ScoreMatchEvaluation_VoicePlus_v220118",
}


def _muster_folder():
    import muster

    return Path(muster.__file__).resolve().parent


def _program(name):
    path = _muster_folder() / "Programs" / name
    return str(path.with_suffix(".exe") if os.name == "nt" else path)


def compile_muster():
    """Compile the programs with g++ if there is one, otherwise with `pip install ziglang`."""
    folder = _muster_folder()
    (folder / "Programs").mkdir(exist_ok=True)
    compiler = [shutil.which("g++")] if shutil.which("g++") else [sys.executable, "-m", "ziglang", "c++"]

    def build(item):
        name, source = item
        command = compiler + ["-O2", "-w", str(folder / "Code" / f"{source}.cpp"), "-o", _program(name)]
        subprocess.run(command, check=True)
        return name

    with ThreadPoolExecutor(4) as pool:
        for name in pool.map(build, MUSTER_PROGRAMS.items()):
            print("compiled", name)


def muster_scores(est, gt, timeout=900):
    """Same steps as `muster.muster`, without the shell script. Returns None if they fail."""
    from muster.muster import handle_score_file, parse_line_to_dict

    with tempfile.TemporaryDirectory() as tmp:

        def run(name, *files, output=None):
            subprocess.run([_program(name), *files], cwd=tmp, stdout=output or subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=timeout)

        try:
            # `postprocess_score` has already cleaned the score. MUSTER would do it again, and
            # break some ties. The file is measured like it is written for the user.
            handle_score_file(est, f"{tmp}/est.xml", False)
            handle_score_file(gt, f"{tmp}/gt.xml", True)
            run("MusicXMLToFmt3x", "est.xml", "est_fmt3x.txt")
            run("Fmt3xToSpr", "est_fmt3x.txt", "est_spr.txt")
            run("MusicXMLToHMM", "gt.xml", "gt_hmm.txt")
            run("MusicXMLToFmt3x", "gt.xml", "gt_fmt3x.txt")
            run("ScorePerfmMatcher", "gt_hmm.txt", "est_spr.txt", "est_pre.txt", "0.01")
            run("ErrorDetection", "gt_fmt3x.txt", "gt_hmm.txt", "est_pre.txt", "est_err.txt")
            run("RealignmentMOHMM", "gt_fmt3x.txt", "gt_hmm.txt", "est_err.txt", "est_match.txt", "0.3")
            with open(f"{tmp}/out.txt", "w") as f:
                run("ScoreMatchEvaluation_VoicePlus", "gt_fmt3x.txt", "est_fmt3x.txt", "est_match.txt", "est_detail.txt", "-1", output=f)
            with open(f"{tmp}/out.txt") as f:
                return parse_line_to_dict(f.readline())
        except (ValueError, OSError, subprocess.TimeoutExpired) as e:
            print("MUSTER failed:", repr(e)[:200])
            return None


def compare_scores(est, gt, full=True):
    """All measures for one written score: a music21 score or the path of a MusicXML file.

    `full` adds the key signature, the time signature, the clef and the voice of each note.
    """
    from utils import score_similarity_normalized

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = {f"muster.{k}": v for k, v in (muster_scores(est, gt) or {}).items()}
        result.update({f"sim.{k}": v for k, v in score_similarity_normalized(est, gt, full=full).items()})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--compile", action="store_true", required=True)
    parser.parse_args()
    compile_muster()
