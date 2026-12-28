"""tools/movement_raw.py: only the 54 children for development come through."""
import json
import os

import numpy as np

from conftest import AGENTS
from tools import movement_raw as m


def test_no_locked_child_comes_through(tmp_path, capsys):
    dev, locked = (sorted({str(c) for c in np.load(os.path.join(AGENTS, "data", f"movement_{part}.npz"))["child"]}) for part in ("dev", "locked"))
    head = ["time", "sensor_id", *m.USE]
    raw = tmp_path / "raw.csv"
    raw.write_text("\n".join([",".join(head)] + [f"x,y,{c},1,1,2,3,4,5,6" for c in dev[:2] + locked[:2]]) + "\n")
    out = str(tmp_path / "out" / "movement_raw.csv")
    assert m.main(str(raw), out) == 2
    with open(out, encoding="utf-8") as f:
        assert f.read().splitlines() == ["child,activity,ax,ay,az,gx,gy,gz"] + [f"{c},1,1,2,3,4,5,6" for c in dev[:2]]
    said = capsys.readouterr().out
    assert "is it the right file?" in said and not any(json.dumps(c) in said for c in locked)
