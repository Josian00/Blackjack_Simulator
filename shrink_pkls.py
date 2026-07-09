"""
shrink_pkls.py

Rewrite the saved agent pickles in ``results/`` without the bulky, unused fields,
keeping only what an agent needs to load and play.

Every pickle is ~99% ``reward_history`` (one float per training episode -- e.g.
858 MB of a 859 MB file), plus, in some older betting pickles, a second legacy
``returns`` list of the same size. Neither is ever read back: evaluation and every
reload discard ``reward_history``, and convergence curves are plotted in-memory at
training time. The actual policy (``Q`` / ``play_policy``) is only a few KB.

Dropping those fields turns each file from hundreds of MB into ~20 KB while the
agent still loads and plays identically.

Usage:
    python shrink_pkls.py                   # dry run: report what would be reclaimed
    python shrink_pkls.py --out results_slim  # write slim COPIES there, originals kept
    python shrink_pkls.py --apply           # rewrite each file in place (atomic)

``--out`` is non-destructive: the originals in results/ are untouched and slim
copies are written to the given folder (swap them into results/ when you are
ready to reclaim the space). ``--apply`` is irreversible: it rewrites each file in
place, permanently discarding the per-episode training curve (the convergence
PNGs are already generated from it, so this is only the raw data, not the
figures).
"""

import os
import sys
import glob
import pickle

RESULTS_DIR = "results"
# Fields that are never needed to load/play an agent and dominate the file size.
BLOAT_KEYS = ("reward_history", "returns")


def _mb(n_bytes):
    return n_bytes / 1048576


def slim_payload(data):
    """Return a copy of the pickle dict with the bloat fields removed.
    ``reward_history`` is kept as an empty list so ``Agent.load`` stays uniform."""
    trimmed = {k: v for k, v in data.items() if k not in BLOAT_KEYS}
    trimmed["reward_history"] = []
    return trimmed


def process(path, apply, out_dir):
    before = os.path.getsize(path)
    with open(path, "rb") as f:
        data = pickle.load(f)

    if not isinstance(data, dict):
        return before, before, "skipped (not a dict payload)"

    trimmed = slim_payload(data)
    del data  # free the big list before re-pickling

    blob = pickle.dumps(trimmed, protocol=pickle.HIGHEST_PROTOCOL)
    after = len(blob)

    if out_dir:  # non-destructive: write a slim copy, leave the original alone
        os.makedirs(out_dir, exist_ok=True)
        dest = os.path.join(out_dir, os.path.basename(path))
        with open(dest, "wb") as f:
            f.write(blob)
        after = os.path.getsize(dest)
        note = f"copy -> {dest}"
    elif apply:
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            f.write(blob)
        os.replace(tmp, path)  # atomic: never leaves a half-written pickle
        after = os.path.getsize(path)
        note = "rewritten in place"
    else:
        note = "would rewrite"

    return before, after, note


def _parse_out_dir(args):
    if "--out" not in args:
        return None
    i = args.index("--out")
    if i + 1 >= len(args):
        sys.exit("--out requires a directory argument, e.g. --out results_slim")
    return args[i + 1]


def main():
    args = sys.argv[1:]
    apply = "--apply" in args
    out_dir = _parse_out_dir(args)
    paths = sorted(glob.glob(os.path.join(RESULTS_DIR, "*.pkl")),
                   key=os.path.getsize, reverse=True)
    if not paths:
        print(f"No pickles found in {RESULTS_DIR}/.")
        return

    if out_dir:
        mode = f"COPYING slim files to {out_dir}/ (originals kept)"
    elif apply:
        mode = "APPLYING (rewriting in place)"
    else:
        mode = "DRY RUN (no files changed)"
    print(f"{mode} -- {len(paths)} pickle(s) in {RESULTS_DIR}/\n")
    print(f"{'before':>10}  {'after':>10}  {'saved':>10}  file")
    print("-" * 60)

    total_before = total_after = 0
    for path in paths:
        try:
            before, after, note = process(path, apply, out_dir)
        except Exception as e:  # keep going if one file is corrupt/unreadable
            print(f"{'ERROR':>10}  {'':>10}  {'':>10}  {path}  ({e})")
            continue
        total_before += before
        total_after += after
        print(f"{_mb(before):9.2f}M  {_mb(after):9.3f}M  "
              f"{_mb(before - after):9.2f}M  {os.path.basename(path)}  [{note}]")

    print("-" * 60)
    print(f"{_mb(total_before):9.2f}M  {_mb(total_after):9.3f}M  "
          f"{_mb(total_before - total_after):9.2f}M  TOTAL")
    if out_dir:
        print(f"\nSlim copies written to {out_dir}/; originals in {RESULTS_DIR}/ untouched.")
        print(f"To reclaim the space once you're confident, copy them over the "
              f"originals: cp {out_dir}/*.pkl {RESULTS_DIR}/")
    elif not apply:
        print("\nRe-run with --apply to rewrite in place, or --out DIR to write slim copies.")


if __name__ == "__main__":
    main()
