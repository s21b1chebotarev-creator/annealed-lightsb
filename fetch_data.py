"""Download checked public benchmark files only on explicit request."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

FILES = {
    # ngushchin/EntropicOTBenchmark, benchmark/gaussian_mixture_benchmark.py
    "benchmark.zip": ("1HNXbrkozARbz4r8fdFbjvPw8R74n1oiY",
                      "564a64d8f6e17bfa702368a6f9118d3bec9bd3cdd989111cb75e10d8602da656"),
    # ngushchin/LightSB, notebooks/LightSB_alae.ipynb
    "data/latents.npy": ("1ENhiTRsHtSjIjoRu1xYprcpNd8M9aVu8",
                         "46237baaccace670b953de74d62a689b9bdacad50207f97b166c4746f79fb684"),
    "data/gender.npy": ("1SEdsmQGL3mOok1CPTBEfc_O1750fGRtf",
                        "cd1aabbe5b0cfaa917ec94c9b6a675376ceac69b3a430644b016f36da1421538")
}


def fetch(name):
    key, digest = FILES[name]
    url = f"https://drive.usercontent.google.com/download?id={key}&export=download&confirm=t"
    path = Path(name)
    if path.exists():
        blob = path.read_bytes()
    else:
        with urlopen(url, timeout=180) as stream:
            blob = stream.read(150_000_000)
    if hashlib.sha256(blob).hexdigest() != digest:
        raise ValueError(f"{name}: checksum mismatch. Check upstream file and Drive quota.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(blob)
    print("Verified", path)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dataset", choices=["benchmark", "ffhq"])
    args = cli.parse_args()
    for name in FILES:
        if name.startswith("data/") == (args.dataset == "ffhq"):
            fetch(name)
