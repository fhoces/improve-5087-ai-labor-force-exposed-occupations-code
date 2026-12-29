"""For a run on the real inputs: compare out/table4.tsv with Table 4 under the frozen match rule.
    python3 test/compare_table4.py <out/table4.tsv>"""
import csv, os, sys


def match(ours, printed, digits=2):
    within = abs(ours - printed) <= 0.04 * abs(printed) and (ours > 0) == (printed > 0)
    return within and round(ours + 1e-12, digits) == round(printed, digits)


def compare(table_path):
    here = os.path.dirname(os.path.abspath(__file__))
    tg = {r["item"]: float(r["target"]) for r in csv.DictReader(open(os.path.join(here, "targets.tsv")), delimiter="\t")}
    lines = []
    for r in csv.DictReader(open(table_path), delimiter="\t"):
        t = tg[r["technology"]]; v = float(r["share"])
        lines.append(f"{r['technology']}\tours {v:.4f}\tprinted {t:.2f}\t{'match' if match(v, t) else 'miss'}")
    return lines


if __name__ == "__main__":
    print("\n".join(compare(sys.argv[1])))
