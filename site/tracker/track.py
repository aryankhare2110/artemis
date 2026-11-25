"""Update the run tracker (site/tracker/status.json), served at http://10.4.25.50:18790 and via ngrok.

    python3 site/tracker/track.py log "what happened"
    python3 site/tracker/track.py exp v2.5 "name" "0.8700 thin" kept|dropped|running \
        --why "..." --how "..." --result "..." --meaning "..."    (omitted fields keep their old text)
    python3 site/tracker/track.py version v2.2 public=0.861 status="uploaded"
    python3 site/tracker/track.py rec "Upload v2.2 ..."
"""

from __future__ import annotations

import datetime
import json
import sys
from pathlib import Path

PATH = Path(__file__).with_name("status.json")


def now(short=False):
    t = datetime.datetime.now()
    return t.strftime("%d %b %H:%M") if short else t.strftime("%Y-%m-%d %H:%M")


def main(argv):
    s = json.loads(PATH.read_text())
    cmd, rest = argv[0], argv[1:]
    if cmd == "log":
        s["log"].insert(0, [now(True), rest[0]])
    elif cmd == "exp":
        eid, name, score, verdict = rest[:4]
        extra = dict(zip(rest[4::2], rest[5::2]))
        old = next((e for e in s["experiments"] if e["id"] == eid), {})
        new = old | dict(id=eid, name=name, score=score, verdict=verdict)
        for k in ("why", "how", "result", "meaning"):
            if f"--{k}" in extra:
                new[k] = extra[f"--{k}"]
            new.setdefault(k, "")
        s["experiments"] = [new] + [e for e in s["experiments"] if e["id"] != eid]
    elif cmd == "version":
        vid, kv = rest[0], dict(x.split("=", 1) for x in rest[1:])
        row = next((v for v in s["versions"] if v["v"] == vid), None)
        if row is None:
            row = {"v": vid, "what": "", "ruler": None, "thin": None, "expected": None, "public": None, "file": "", "status": ""}
            s["versions"].append(row)
        for k, v in kv.items():
            try:
                row[k] = (None if v == "null" else float(v)) if k in ("ruler", "thin", "expected", "public", "local", "local_known", "local_new") else v
            except ValueError:
                row[k] = v
    elif cmd == "rec":
        s["recommendation"] = rest[0]
    else:
        raise SystemExit(__doc__)
    s["updated"] = now()
    tmp = PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(s, indent=1))
    tmp.replace(PATH)
    print("tracker updated:", cmd, rest[:2])


if __name__ == "__main__":
    main(sys.argv[1:])
