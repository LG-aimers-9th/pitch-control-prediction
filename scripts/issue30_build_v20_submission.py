"""실제 1026점 V19에서 공동 최적화한 V20 제출 ZIP을 만든다."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile
import zipfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ZIP = PROJECT_ROOT / "submissions" / "submission_issue29_v19_mixture_lookup.zip"


def build(residual_alpha: float, lookup_alpha: float, cutoff: int, suffix: str):
    output = PROJECT_ROOT / "submissions" / f"submission_issue30_v20_{suffix}.zip"
    with tempfile.TemporaryDirectory(prefix="issue30_v20_") as temporary:
        package = Path(temporary)
        with zipfile.ZipFile(SOURCE_ZIP) as archive:
            archive.extractall(package)
        meta_path = package / "model" / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["residual_transfer"]["alpha"] = float(residual_alpha)
        meta["residual_transfer"]["month_cutoff"] = int(cutoff)
        meta["residual_lookup"]["alpha"] = float(lookup_alpha)
        meta["residual_lookup"]["month_cutoff"] = int(cutoff)
        meta["ensemble_strategy"] = "v20_v19_jointly_tuned_calibrated_robust_stack"
        meta["v19_actual_score"] = 1026.0
        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(package.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(package))
    print(f"생성 완료: {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--residual-alpha", type=float, default=0.45)
    parser.add_argument("--lookup-alpha", type=float, default=0.15)
    parser.add_argument("--month-cutoff", type=int, default=7)
    parser.add_argument("--suffix", default="recommended")
    args = parser.parse_args()
    build(args.residual_alpha, args.lookup_alpha, args.month_cutoff, args.suffix)


if __name__ == "__main__":
    main()
