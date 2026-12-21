"""Reproduce the research on CPU in isolated processes. No transport or controller calls."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
STUDIES = {
    "001": ("inspect_data.py", "reproduce.py"),
    "002": ("reproduce_steering.py",),
    "003": ("reproduce_study.py",),
    "004": ("reproduce_mapping.py",),
    "005": ("navigate.py",),
    "006": ("reproduce.py", "compare.py"),
    "007": ("spatial_experiment.py",),
}


def run(*args):
    print("+", " ".join(map(str,args)),flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable, "-B", *args],cwd=ROOT,env=env,check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",nargs="?",choices=[*STUDIES,"all"],default="007")
    parser.add_argument("--host-tests",action="store_true",help="Also run simulated XRP host tests")
    options = parser.parse_args()
    run("vendor/verify.py","--installed")
    run("systems/xrp-host/bench/check.py")
    for number,scripts in STUDIES.items():
        if options.study not in (number,"all"):
            continue
        folder = next((ROOT/"experiments").glob(number+"-*")).relative_to(ROOT)
        for name in scripts:
            run(name if number=="001" else folder/name)
        run("-m","unittest","discover","-s","tests" if number=="001" else folder,"-q")
    if options.host_tests:
        run("-m","unittest","discover","-s","systems/xrp-host","-q")
    print("Selected checks completed.")


if __name__=="__main__":
    main()
