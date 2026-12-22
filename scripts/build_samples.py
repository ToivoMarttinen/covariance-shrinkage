"""Create monthly estimation samples from prepared CRSP Parquet files."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thesis_analysis.common import read_config
from thesis_analysis.data import build_samples

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepared", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_samples(args.prepared, args.output, read_config(args.config))
    print(f"Samples saved in {args.output}")

if __name__ == "__main__":
    main()
