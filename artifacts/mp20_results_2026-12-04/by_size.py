"""Stage-1 match by primitive-cell size, pymatgen, cdvae-structural rule, all 9 046 test.csv rows.
Per-row outcomes use the scorer's own functions and are checked against its totals; sizes come
from the stage-1 cases (target_primitive_atoms) and, for the rows the run did not attempt, from
pymatgen's primitive cell of the test.csv CIF."""
import csv, json, sys
from collections import defaultdict
from pathlib import Path
base = Path(sys.argv[1]); sys.path.insert(0, str(base / "code/scripts"))
import score_benchmark_pymatgen_v7 as S
from pymatgen.core import Structure
csv.field_size_limit(10**9)
cif = {row["material_id"]: row["cif"] for row in csv.DictReader(open(base / "ref/test.csv"))}
bins = [(1, 4), (5, 8), (9, 12), (13, 16), (17, 20)]
def bucket(n): return next(f"{a}-{b}" for a, b in bins if a <= n <= b)
report = {}
for arm in ("G", "N"):
    d = json.loads((base / f"scores/stage1_arm-{arm}.pymatgen-mac.json").read_text())
    cases = {c["record_id"]: c for c in json.loads((base / f"scores/stage1_arm-{arm}.json").read_text())["cases"]}
    tr = d["tracks"]["primitive-count"]; rows = d["rows"]["primitive-count"]
    stats = defaultdict(lambda: defaultdict(int)); rms = defaultdict(list)
    totals = {1: 0, 20: 0}
    for r in rows:
        if r["present"]:
            n = cases[r["record_id"]]["target_primitive_atoms"]
        else:
            n = len(Structure.from_str(cif[r["label"]], fmt="cif").get_primitive_structure())
        b = bucket(n); stats[b]["rows"] += 1; stats[b]["absent"] += not r["present"]
        for k in (1, 20):
            hit, value = (S.case_outcome(S._outcomes(r, "pymatgen"), S._valid(r, "cdvae-structural"), k)
                          if r["present"] else (False, None))
            stats[b][f"at_{k}"] += bool(hit); totals[k] += bool(hit)
            if k == 20 and hit and value is not None: rms[b].append(value)
    for k in (1, 20):
        assert totals[k] == tr["metrics"]["cdvae-structural"]["pymatgen"][f"at_{k}"]["matches"], (arm, k)
    report[arm] = {b: {"rows": s["rows"], "absent": s["absent"], "match@1": s["at_1"] / s["rows"],
                       "match@20": s["at_20"] / s["rows"],
                       "median_rms@20": sorted(rms[b])[len(rms[b]) // 2] if rms[b] else None}
                   for b, s in sorted(stats.items(), key=lambda kv: int(kv[0].split("-")[0]))}
    report[arm]["all"] = {"rows": len(rows), "match@1": totals[1] / len(rows), "match@20": totals[20] / len(rows)}
print(json.dumps(report, indent=1))
