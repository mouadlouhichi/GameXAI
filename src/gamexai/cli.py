"""Command-line entry point."""
import argparse
import json
import platform
import time
from pathlib import Path
from importlib.metadata import version
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from . import data, hierarchy, seasonal, stability, faithfulness, blocked
from .plots import residual_plot, paired_intervals, profile_plot


def main(argv=None):
    parser = argparse.ArgumentParser(description="GameXAI multi-level clustering")
    parser.add_argument("--data", type=Path, default=Path("data/beijing"))
    parser.add_argument("--checksums", type=Path, default=Path("data/checksums.json"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--mode", choices=("nested","full","flat"), default="full")
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args(argv)
    paths = data.download(args.data, args.checksums)
    if args.download_only:
        print(f"Verified {len(paths)} station files")
        return
    out = args.output or Path("outputs") / args.mode
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    frame = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    if len(frame) != 420768 or frame.station.nunique() != 12:
        raise ValueError("Unexpected dataset dimensions")
    with threadpool_limits(limits=2):
        if args.mode == "flat":
            from . import flat
            flat.run(frame, out/"flat")
        else:
            hierarchy.run(args.data, out/"beijing.json")
            b = json.loads((out/"beijing.json").read_text())
            residuals = pd.concat([pd.DataFrame(c["attributions"]).assign(parent=c["parent"]) for c in b["children"]])
            residuals.to_csv(out/"cross_level_residuals.csv", index=False)
            residual_plot(residuals, out, "random_residuals")
            assert sum(c["test_n"] for c in b["children"]) == b["rows"]["test"]
            assert max(c["max_partition_identity_abs_error"] for c in b["children"]) < 1e-10
            for p in range(3):
                with np.load(out/"beijing_artifacts"/f"child_{p}_assignments_and_shap.npz") as a:
                    profiles = [np.abs(a["parent_shap"]).mean(0)]
                    profiles.extend(np.abs(a["child_shap"][a["shap_child_labels"]==c]).mean(0)
                                    for c in np.unique(a["shap_child_labels"]))
                    profile_plot(profiles, hierarchy.FEATURES, out, f"parent_{p}_profiles")
            if args.mode == "full":
                from . import comparison, temporal
                for name, mod in (("faithfulness",faithfulness),("seasonal",seasonal),("stability",stability)):
                    mod.run(args.data, out/"beijing.json", out/f"{name}.json")
                blocked.run(args.data, out/"blocked.json")
                local, _, _, _ = comparison.run(frame, out, b)
                paired_intervals(local).to_csv(out/"paired_summary.csv", index=False)
                report = temporal.run(frame, out)
                (out/"temporal_summary.json").write_text(json.dumps(report, indent=2))
                residual_plot(pd.read_csv(out/"future_residuals.csv"), out, "temporal_residuals")
    manifest = dict(mode=args.mode, rows=len(frame), threads=2, elapsed_seconds=time.perf_counter()-start,
                    python=platform.python_version(), platform=platform.platform(),
                    versions={p:version(p) for p in ("numpy","pandas","scipy","scikit-learn","lightgbm","shap","lime","matplotlib")},
                    inputs={p.name:hierarchy.digest(p) for p in paths},
                    artifacts={str(p.relative_to(out)):hierarchy.digest(p) for p in sorted(out.rglob("*")) if p.is_file()})
    (out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(f"Results: {out.resolve()}")


if __name__ == "__main__":
    main()
