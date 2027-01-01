"""Time ferx on the models of this folder. See README.md.

    python3 bench/core_scaling_3740/run.py [--ferx PATH] [--cores 1 4 8 16] [--reps 3] [--models lin1 ...]

Prints one Markdown row per model: the median over --reps of the estimation plus covariance
seconds that ferx reports, for each core count, and the OFV. Runs go one at a time. Stops with
an error when a run fails, does not converge, has no covariance step, or gives another OFV than
the model's other runs, because its time would then not be comparable.
"""
import argparse
import pathlib
import re
import shutil
import statistics
import subprocess
import sys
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
        run = subprocess.run(cmd, cwd=tmp, capture_output=True, text=True)
        if run.returncode != 0:
            sys.exit(f"{data}, {cores} cores: ferx failed\n{run.stderr or run.stdout}")
        text = (pathlib.Path(tmp) / "m-fit.yaml").read_text()

    def value(key):
        found = re.search(rf"(?m)^\s*{key}:\s*(\S+)", text)
        return found[1] if found else sys.exit(f"{data}, {cores} cores: no `{key}` in the fit file")

    if value("converged") != "true":
        sys.exit(f"{data}, {cores} cores: the fit did not converge")
    covariance = float(value("covariance_wall_time_secs"))
    if covariance == 0:
        sys.exit(f"{data}, {cores} cores: the covariance step did not run")
    return float(value("focei_wall_time_secs")) + covariance, value("ofv")


def positive(text):
    if int(text) < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return int(text)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ferx", default=str(HERE.parents[1] / "target" / "release" / "ferx"))
    ap.add_argument("--cores", type=positive, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--reps", type=positive, default=3)
    ap.add_argument("--models", nargs="+", choices=MODELS + [LARGE], default=MODELS + [LARGE])
    a = ap.parse_args()
    found = shutil.which(a.ferx)
    if not found:
        ap.error(f"no ferx program at {a.ferx}")
    ferx = str(pathlib.Path(found).resolve())
    print("| Model | " + " | ".join(str(c) for c in a.cores) + " | OFV |")
    print("|---" * (len(a.cores) + 2) + "|")
    with tempfile.TemporaryDirectory() as tmp:
        for name in a.models:
            model = HERE / ("lin1" if name == LARGE else name) / "model.ferx"
            data = model.with_name("data.csv")
            if name == LARGE:
                data = pathlib.Path(tmp) / "large.csv"
                write_large(data)
            cells, ofvs = [], set()
            for c in a.cores:
                runs = [fit(ferx, model, data, c) for _ in range(a.reps)]
                cells.append(f"{statistics.median(t for t, _ in runs):.2f}")
                ofvs.update(ofv for _, ofv in runs)
            if len(ofvs) > 1:
                sys.exit(f"{name}: the OFV differs between runs: {sorted(ofvs)}")
            print(f"| `{name}` | " + " | ".join(cells) + f" | {float(ofvs.pop()):.3f} |", flush=True)


if __name__ == "__main__":
    main()
