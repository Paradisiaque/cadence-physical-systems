"""Create a public replay archive from the Git index and a separate local checkpoint copy."""
from hashlib import sha256
from pathlib import Path
import json
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile
from verify_study import ROOT, RUN, verify

REPO = ROOT.parents[1]
DIST = ROOT/"dist"
PREFIX = "cadence-physical-systems"
MAPPING = ROOT/"data/mapping"
SURVEY = MAPPING/"UNAVAILABLE_MAPPING_SESSION"
ROAM = ROOT/"data/roam"
VIEWER = ("index.html", "trajectory.json", "viewer.js", "room.js", "xrp-model.js",
          "vendor/three.module.min.js", "vendor/BufferGeometryUtils.js",
          "vendor/RoundedBoxGeometry.js", "vendor/LICENSE")


def spatial_candidate(clean):
    """Verify all staged spatial files before considering the private candidate."""
    study = clean/"experiments/007-xrp-spatial"
    if study.is_symlink():
        raise ValueError("Linked 007 study directory")
    if not study.exists():
        return None
    manifest = study/"manifest.json"
    actual = {}
    for path in study.rglob("*"):
        if path.is_symlink():
            raise ValueError("Linked file in staged 007 study")
        if path.is_file() and path != manifest:
            actual[path.relative_to(study).as_posix()] = sha256(path.read_bytes()).hexdigest()
    if not manifest.is_file() or json.loads(manifest.read_text()) != actual:
        raise ValueError("Staged 007 files differ from the manifest")

    candidate = ROOT/"data/spatial/007/candidate.npz"
    if not candidate.exists():
        return None
    if not candidate.is_file() or candidate.resolve() != candidate:
        raise ValueError("Invalid or linked 007 checkpoint")
    from cadence import Brain
    from cadence.space.map import Map
    from cadence_xrp.spatial import weights

    expected = json.loads((study/"report.json").read_text())["training"]["weights"]
    brain = Brain.load(candidate, backend="cpu")
    if (not isinstance(brain.space, Map) or brain.space.observation().any()
            or not isinstance(expected, str) or weights(brain) != expected):
        raise ValueError("007 candidate needs a clean native map and matching trained weights")
    return candidate


def checkpoints(clean, sessions):
    """Return private archive names and paths. Never copy a session directory."""
    files = {"steering.npz": ROOT/"data/steering/steering.npz"}
    for i in range(4):
        name = f"yaw-{i:02d}.npz"
        files[name] = RUN/name
        files[f"004-xrp-mapping/{name}"] = SURVEY/name
    transfer = clean/"experiments/004-xrp-mapping/transfer"
    for version, report in (("transfer-v1","rejected"), ("transfer-v2","report")):
        hashes = json.loads((transfer/f"{report}.json").read_text())["files"]
        for name in ("steering.npz","yaw.npz"):
            path = MAPPING/version/name
            if path.resolve() != path or sha256(path.read_bytes()).hexdigest() != hashes[name]:
                raise ValueError(f"Incorrect 004 checkpoint in {version}")
            files[f"004-xrp-mapping/{version}/{name}"] = path
    number = 0
    for session in sessions:
        result = session/"result.json"
        if not result.is_file() or result.resolve() != result:
            continue
        record = json.loads(result.read_text())
        if record.get("complete") is not True or record.get("shutdown_ack") is not True:
            continue
        decisions = record["decisions"]
        if not isinstance(decisions, list) or len(decisions) > 22:
            raise ValueError("Unexpected 006 decision count")
        number += 1
        for i in range(len(decisions)+1):
            name = f"step-{i:02d}.npz"
            files[f"006/run-{number:02d}/{name}"] = session/"checkpoints"/name
    candidate = spatial_candidate(clean)
    if candidate is not None:
        files["007-xrp-spatial/candidate.npz"] = candidate
    for name, path in files.items():
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing or linked private checkpoint for {name}")
    return files


PLACE = Path("vendor/cadence-net/src/cadence/modules/place.npz")
PLACE_SHA = "e0fb10e28d8e8d9ce95cb56262941763ab24b3b361014148ba3b880320305f36"


def package():
    from export_roam import export
    verify()
    export()
    DIST.mkdir(exist_ok=True)
    with TemporaryDirectory() as folder:
        clean = Path(folder)/PREFIX
        clean.mkdir()
        subprocess.run(["git","checkout-index","--all",f"--prefix={clean}/"],cwd=REPO,check=True)
        evidence = Path("experiments/006-xrp-autonomy")
        for name in ("trace.json","autonomy.py","replay.html","summary.json","manifest.json"):
            if (clean/evidence/name).read_bytes() != (REPO/evidence/name).read_bytes():
                raise ValueError(f"Staged 006 evidence differs from verified {name}")
        navigation = clean/"experiments/005-xrp-navigation"
        for name in VIEWER:
            if not (navigation/name).is_file():
                raise ValueError(f"Missing staged 005 viewer file {name}")
        sessions = sorted(p for p in ROAM.glob("*") if p.is_dir() and not p.is_symlink())
        weights = checkpoints(clean, sessions)
        forbidden = list(json.loads((ROOT/"data/connection/xrp.json").read_text()).values())
        forbidden += [RUN.name, SURVEY.name, str(Path.home())]
        forbidden += [p.name for p in sessions if (p/"result.json").is_file()]
        forbidden = [value.encode() for value in forbidden if isinstance(value,str) and value]
        public = sorted(p for p in clean.rglob("*") if p.is_file())
        for f in public:
            shipped = f.relative_to(clean)==PLACE and sha256(f.read_bytes()).hexdigest()==PLACE_SHA
            if (not shipped and f.suffix.lower() in {".npz",".log",".sqlite3",".pyc",".lock"}) or f.is_symlink():
                raise ValueError(f"Excluded material in {f.name}")
            data = f.read_bytes()
            relative = f.relative_to(clean).as_posix().encode()
            if any(value in data or value in relative for value in forbidden):
                raise ValueError(f"Excluded material in {f.name}")
        for private, name in [(False,"Cadence-XRP-Research.zip"), (True,"Cadence-XRP-Local-Checkpoints.zip")]:
            target = DIST/name
            with ZipFile(target,"w",compression=ZIP_DEFLATED,compresslevel=9) as z:
                for f in public:
                    z.write(f,f.relative_to(folder))
                if private:
                    target.chmod(0o600)
                    for member, f in weights.items():
                        z.write(f,"local-checkpoints/"+member)
                    z.writestr("local-checkpoints/README.txt",
                               "Private local copy. Keep these checkpoints out of Git. Public replays "
                               "rebuild their models from the published inputs.\n"
                               "002 and 003 use steering.npz and yaw-00 through yaw-03 at this level.\n"
                               "004-xrp-mapping contains the rejected transfer-v1 and accepted transfer-v2 "
                               "models plus yaw-00 through yaw-03 from the measured survey.\n"
                               "005 uses the accepted steering model from 004.\n"
                               "006, when present, contains only step checkpoints from completed sessions "
                               "with acknowledged shutdown, numbered locally in this archive.\n"
                               "007-xrp-spatial/candidate.npz, when present, is a simulation-only "
                               "candidate with an empty spatial map.\n")
            with ZipFile(target) as z:
                included = {p for p in z.namelist() if p.endswith(".npz")}
                expected = {"local-checkpoints/"+member for member in weights} if private else set()
                if (clean/PLACE).is_file():
                    expected.add(PREFIX+"/"+PLACE.as_posix())
                if z.testzip() is not None or included != expected:
                    raise ValueError(f"Archive integrity or checkpoint selection failed for {name}")
                print(name,len(z.namelist()),"files",target.stat().st_size,"bytes")
            (DIST/(name+".sha256")).write_text(sha256(target.read_bytes()).hexdigest()+"  "+name+"\n")


if __name__ == "__main__":
    package()
