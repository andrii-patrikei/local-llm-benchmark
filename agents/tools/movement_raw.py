"""The raw signals of the 54 children for development, for examples/pairs_map.md. The 27 locked children are left out, nothing of them is printed.

  python tools/movement_raw.py physical_exercise.csv        # writes runs/movement_raw.csv (63 MB, not in git)
The file physical_exercise.csv (191 MB) belongs to the article: https://doi.org/10.5281/zenodo.10984137
"""
import csv
import os
import sys

import numpy as np

AGENTS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USE = ["student_id", "activity_id", "accelerometer_x", "accelerometer_y", "accelerometer_z", "gyroscope_x", "gyroscope_y", "gyroscope_z"]


def main(raw, out=os.path.join(AGENTS, "runs", "movement_raw.csv")):
    with np.load(os.path.join(AGENTS, "data", "movement_dev.npz")) as f:
        kids = set(map(str, f["child"]))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    lines, found = 0, set()
    with open(raw, encoding="utf-8-sig", newline="") as f, open(out, "w", encoding="utf-8", newline="\n") as g:
        rows, w = csv.reader(f), csv.writer(g, lineterminator="\n")
        head = next(rows)
        place = [head.index(u) for u in USE]
        w.writerow(["child", "activity", "ax", "ay", "az", "gx", "gy", "gz"])
        for row in rows:
            if row[place[0]] in kids:
                w.writerow([row[i] for i in place])
                lines += 1
                found.add(row[place[0]])
    print(f"{out}: {lines:,} lines, {len(found)} children. " + ("Right." if (lines, len(found)) == (944345, 54) else "This should be 944,345 lines and 54 children: is it the right file?"))
    return lines


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
