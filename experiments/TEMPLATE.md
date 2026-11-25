# New experiment

Copy this file, pick the next ID, and add a row to [README.md](README.md) before running.

## Hypothesis

What should improve, on which protocol, and what would refute it.

## Change

The one intended change vs the named baseline (usually thinned v2.2 or v2.5). Name the source files.

## Command

```bash
# host, interpreter, git HEAD, inlier checksum, exact command
python3 scripts/34_validate_v2.py --version v2.5 --thin-report 3
```

## Result

A→B / B→A, mean, comparison to the baseline on identical splits.

## Verdict

kept / dropped, and the next step.
