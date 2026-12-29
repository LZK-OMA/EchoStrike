"""Archived single-round launcher. Use the studio module for the web interface."""
import os
import subprocess
import sys
from pathlib import Path


def main():
    repo = Path(__file__).resolve().parents[2]  # docs/archive/ -> project root
    data = repo / "outputs/ASR4-Dust2"
    candidates = [data / "cn-runtime", repo / "outputs/asr3-deps",
                  repo.parents[1] / "hw3/.pydeps", repo.parent / "local-data/dust2-pilot/deps"]
    paths = [str(p) for p in candidates if p.is_dir()]
    if os.environ.get("PYTHONPATH"):
        paths.append(os.environ["PYTHONPATH"])
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false",
               NUMBA_CACHE_DIR=str(data / "cn-numba"), HF_HOME=str(data / "hf"))
    try:
        return subprocess.call([sys.executable, "-B", "-m", "src.multiasr", *sys.argv[1:]],
                               env=env, cwd=repo)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
