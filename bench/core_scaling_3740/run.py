"""Time ferx on the models of this folder. See README.md.

    python3 bench/core_scaling_3740/run.py [--ferx PATH] [--cores 1 4 8 16] [--reps 3] [--models lin1 ...]

Prints one Markdown row per model: the median over --reps of the estimation plus covariance
seconds that ferx reports, for each core count, and the OFV. Runs go one at a time.
"""
import argparse
import pathlib
import re
import statistics
import subprocess
import tempfile

HERE = pathlib.Path(__file__).resolve().parent
MODELS = sorted(p.parent.name for p in HERE.glob("*/model.ferx"))
LARGE = "lin1_large"  # lin1 with its 500 subjects repeated 10 times under new IDs


def write_large(path):
    header, *rows = (HERE / "lin1" / "data.csv").read_text().splitlines()
    split = [r.split(",", 1) for r in rows]
    n = max(int(i) for i, _ in split)
    out = [f"{int(i) + k * n},{rest}" for k in range(10) for i, rest in split]
    path.write_text("\n".join([header, *out]) + "\n")


def fit(ferx, model, data, cores):
    with tempfile.TemporaryDirectory() as tmp:
        (pathlib.Path(tmp) / "m.ferx").write_text(model.read_text())
        cmd = [ferx, "m.ferx", "--data", str(data), "--threads", str(cores)]
        subprocess.run(cmd, cwd=tmp, check=True, capture_output=True, text=True)
        text = (pathlib.Path(tmp) / "m-fit.yaml").read_text()

    def value(key):
        return float(re.search(rf"(?m)^\s*{key}:\s*(\S+)", text)[1])

    return value("focei_wall_time_secs") + value("covariance_wall_time_secs"), value("ofv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ferx", default=str(HERE.parents[1] / "target" / "release" / "ferx"))
    ap.add_argument("--cores", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--models", nargs="+", choices=MODELS + [LARGE], default=MODELS + [LARGE])
    a = ap.parse_args()
    ferx = str(pathlib.Path(a.ferx).resolve())
    print("| Model | " + " | ".join(str(c) for c in a.cores) + " | OFV |")
    print("|---" * (len(a.cores) + 2) + "|")
    with tempfile.TemporaryDirectory() as tmp:
        for name in a.models:
            model = HERE / ("lin1" if name == LARGE else name) / "model.ferx"
            data = model.with_name("data.csv")
            if name == LARGE:
                data = pathlib.Path(tmp) / "large.csv"
                write_large(data)
            cells, ofv = [], None
            for c in a.cores:
                runs = [fit(ferx, model, data, c) for _ in range(a.reps)]
                cells.append(f"{statistics.median(t for t, _ in runs):.2f}")
                ofv = runs[0][1]
            print(f"| `{name}` | " + " | ".join(cells) + f" | {ofv:.3f} |", flush=True)


if __name__ == "__main__":
    main()
