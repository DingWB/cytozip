#!/usr/bin/env python
"""Per-cell ``.cz`` files vs one ``catcz``'d file: build + gene-query benchmark.

Sub-commands
------------
``build``   -- ``catcz`` a directory of per-cell ``.cz`` into one file
               (``chunk_dims=['chrom', 'cell_id']``); reports time and size.
``query``   -- open ``--cells`` (a directory of per-cell files OR a catcz'd
               file) with :class:`cytozip.dataloader.CzWindowLoader` and run
               ``load_region`` for each gene (+/- ``--flank``), ``--repeat``
               passes (pass 1 cold, later passes hot). Writes a JSON record.
``report``  -- print the speed-up table from two or more ``query`` JSONs.

Example::

    python tests/bench_catcz_query.py build --cells cz_dir/ --out all.cz
    python tests/bench_catcz_query.py query --cells cz_dir/ --label percell \\
        --reference ref.allc.cz --index ref.CGN.index --threads 16 --json percell.json
    python tests/bench_catcz_query.py query --cells all.cz --label catcz ... --json catcz.json
    python tests/bench_catcz_query.py report percell.json catcz.json
"""
import argparse
import glob
import hashlib
import json
import os
import resource
import sys
import time

import numpy as np

GENES_HG38 = {
    "FOXP2": ("chr7", 114086327, 114693772),
    "DRD1": ("chr5", 175440036, 175444182),
    "DRD2": ("chr11", 113409615, 113475398),
}


def _fmt_bytes(n):
    n = float(n)
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return "%.1f %s" % (n, u)
        n /= 1024.0


def cmd_build(args):
    from cytozip.cz import Writer
    files = sorted(glob.glob(os.path.join(os.path.expanduser(args.cells), "*.cz")))
    if args.n_cells:
        files = files[:args.n_cells]
    if not files:
        sys.exit("no .cz in %s" % args.cells)
    total_in = sum(os.path.getsize(f) for f in files)
    os.environ.setdefault("CYTOZIP_CATCZ_PREFETCH", str(args.prefetch))
    out = os.path.expanduser(args.out)
    print("[build] catcz %d files (%s) -> %s  (prefetch=%s)" % (
        len(files), _fmt_bytes(total_in), out, os.environ["CYTOZIP_CATCZ_PREFETCH"]))
    t0 = time.perf_counter()
    w = Writer(output=out, formats=["B", "B"], columns=["mc", "cov"],
               chunk_dims=["chrom", "cell_id"])
    w.catcz(input=files, key_added="cell_id")
    dt = time.perf_counter() - t0
    size = os.path.getsize(out)
    rec = {"n_cells": len(files), "bytes_in": total_in, "bytes_out": size,
           "build_s": round(dt, 2), "MB_per_s": round(total_in / dt / 1e6, 1), "out": out}
    print("[build] done in %.1f s (%.0f MB/s), output %s" % (dt, rec["MB_per_s"], _fmt_bytes(size)))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rec, fh, indent=2)


def cmd_query(args):
    from cytozip.dataloader import CzWindowLoader
    cells = os.path.expanduser(args.cells)
    if os.path.isdir(cells) and args.n_cells:
        cells = sorted(glob.glob(os.path.join(cells, "*.cz")))[:args.n_cells]
    genes = []
    for g in args.genes.split(","):
        g = g.strip()
        if g not in GENES_HG38:
            sys.exit("unknown gene %s (built-in: %s)" % (g, sorted(GENES_HG38)))
        chrom, s, e = GENES_HG38[g]
        genes.append((g, chrom, max(1, s - args.flank), e + args.flank))
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    print("[query] label=%s cells=%s threads=%d RLIMIT_NOFILE=%d/%d" % (
        args.label, args.cells, args.threads, soft, hard))
    passes = []
    for p in range(args.repeat):
        t0 = time.perf_counter()
        loader = CzWindowLoader(os.path.expanduser(args.reference), cells,
                                index=os.path.expanduser(args.index) if args.index else None,
                                threads=args.threads)
        t_open = time.perf_counter() - t0
        n_cells = len(loader.cell_ids)
        per_gene = {}
        checks = {}
        for name, chrom, s, e in genes:
            t1 = time.perf_counter()
            pos, mc, cov = loader.load_region(chrom, s, e)
            dt = time.perf_counter() - t1
            per_gene[name] = round(dt, 3)
            # layout-independent fingerprint of the result (cells sorted by id)
            order = np.argsort(np.array(loader.cell_ids))
            h = hashlib.md5()
            h.update(mc[order].tobytes()); h.update(cov[order].tobytes())
            checks[name] = {"shape": list(mc.shape), "cov_sum": int(cov.sum()),
                            "md5": h.hexdigest()}
            print("  pass %d %-6s %s:%d-%d  %d sites  %.2f s" % (
                p + 1, name, chrom, s, e, mc.shape[1], dt))
        loader.close()
        total = time.perf_counter() - t0
        passes.append({"pass": p + 1, "state": "cold" if p == 0 else "hot",
                       "open_s": round(t_open, 3), "genes_s": per_gene,
                       "total_s": round(total, 3)})
        print("  pass %d: open %.2f s, genes %.2f s, total %.2f s (%d cells)" % (
            p + 1, t_open, sum(per_gene.values()), total, n_cells))
    rec = {"label": args.label, "cells": args.cells, "n_cells": n_cells,
           "threads": args.threads, "index": args.index, "flank": args.flank,
           "genes": [g[0] for g in genes], "passes": passes, "checks": checks,
           "host": os.uname().nodename}
    with open(args.json, "w") as fh:
        json.dump(rec, fh, indent=2)
    print("[query] wrote %s" % args.json)


def cmd_report(args):
    recs = [json.load(open(p)) for p in args.jsons]
    base = recs[0]
    print("%-10s %-5s %6s %9s %9s %9s %9s" % ("label", "state", "cells", "open(s)", "genes(s)",
                                             "total(s)", "speedup"))
    for r in recs:
        for p in r["passes"]:
            bp = next((q for q in base["passes"] if q["pass"] == p["pass"]), None)
            sp = (bp["total_s"] / p["total_s"]) if bp and p["total_s"] else float("nan")
            print("%-10s %-5s %6d %9.2f %9.2f %9.2f %8.1fx" % (
                r["label"], p["state"], r["n_cells"], p["open_s"],
                sum(p["genes_s"].values()), p["total_s"], sp))
    for r in recs[1:]:
        same = all(r["checks"][g]["md5"] == base["checks"][g]["md5"] for g in base["checks"])
        print("results identical to %s: %s" % (base["label"], same))
        if not same:
            for g in base["checks"]:
                print("  ", g, base["checks"][g], r["checks"].get(g))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--cells", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--n-cells", type=int, default=0)
    b.add_argument("--prefetch", type=int, default=8)
    b.add_argument("--json", default=None)
    q = sub.add_parser("query")
    q.add_argument("--cells", required=True, help="per-cell directory or catcz .cz")
    q.add_argument("--n-cells", type=int, default=0, help="directory input: first N cells")
    q.add_argument("--label", required=True)
    q.add_argument("--reference", required=True)
    q.add_argument("--index", default=None)
    q.add_argument("--genes", default="FOXP2,DRD1,DRD2")
    q.add_argument("--flank", type=int, default=2000)
    q.add_argument("--threads", type=int, default=16)
    q.add_argument("--repeat", type=int, default=2)
    q.add_argument("--json", required=True)
    r = sub.add_parser("report")
    r.add_argument("jsons", nargs="+")
    args = ap.parse_args()
    {"build": cmd_build, "query": cmd_query, "report": cmd_report}[args.cmd](args)


if __name__ == "__main__":
    main()
