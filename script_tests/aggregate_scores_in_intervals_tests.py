import subprocess
import sys
from pathlib import Path

from bx.binned_array import BinnedArray


def test_binned(tmp_path: Path) -> None:
    scores = BinnedArray(128, max_size=1000)
    for i, score in enumerate((1.0, 2.0, 6.0)):
        scores[200 + i] = score
    with (tmp_path / "chr1.ba").open("wb") as f:
        scores.to_file(f)
    intervals = tmp_path / "intervals.bed"
    intervals.write_text("chr1\t200\t203\nchr1\t201\t210\nchr1\t500\t510\nchr2\t0\t10\n")
    output = subprocess.check_output(
        [sys.executable, "scripts/aggregate_scores_in_intervals.py", "--binned", tmp_path, intervals], text=True
    )
    assert output.splitlines() == [
        "chr1\t200\t203\t3.0\t1.0\t6.0",
        "chr1\t201\t210\t4.0\t2.0\t6.0",
        "chr1\t500\t510\tnan\tnan\tnan",
        "chr2\t0\t10\tnan\tnan\tnan",
    ]
