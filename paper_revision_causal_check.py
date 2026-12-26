import pandas as pd
import numpy as np
import features_lodo as F


CSV_PATH = "features_normal.csv"

CALIBRATION_FRAMES = 1800

# Existing experiment values
WHOLE_RESULTS = {
    "001": 0.7177,
    "002": 0.7890,
    "005": 0.8128,
    "006": 0.6401,
}

CALIBRATED_RESULTS = {
    "001": 0.7184,
    "002": 0.8064,
    "005": 0.8162,
    "006": 0.6977,
}

print("=" * 70)
print("CAUSAL CALIBRATION CHECK")
print("=" * 70)

print()
print("Loading dataset...")

raw = F.load(CSV_PATH)

print()
print("Dataset:")
print("Rows   :", len(raw))
print("Drivers:", sorted(raw["driver"].astype(str).unique()))
print("Streams:", raw["stream"].nunique())

print()
print("=" * 70)
print("STREAM LENGTH CHECK")
print("=" * 70)

stream_lengths = (
    raw.groupby(
        ["driver", "stream"]
    )
    .size()
    .reset_index(name="frames")
)

stream_lengths["driver"] = (
    stream_lengths["driver"]
    .astype(str)
)


print()
print(stream_lengths.to_string(index=False))


print()
print("Minimum stream length:",
      stream_lengths["frames"].min())

print("Maximum stream length:",
      stream_lengths["frames"].max())

short_streams = stream_lengths[
    stream_lengths["frames"] < CALIBRATION_FRAMES
]

print()
print(
    f"Streams shorter than "
    f"{CALIBRATION_FRAMES} frames:",
    len(short_streams)
)

if len(short_streams) > 0:

    print()
    print(
        "SHORT STREAMS:"
    )

    print(
        short_streams.to_string(
            index=False
        )
    )

else:

    print(
        f"All streams contain at least "
        f"{CALIBRATION_FRAMES} frames."
    )

print()
print("=" * 70)
print("CALIBRATION COVERAGE")
print("=" * 70)

coverage = (
    stream_lengths
    .groupby("driver")
    .agg(
        streams=("stream", "count"),
        min_frames=("frames", "min"),
        mean_frames=("frames", "mean"),
        total_frames=("frames", "sum")
    )
    .reset_index()
)

coverage["calibration_frames_per_stream"] = np.minimum(
    coverage["mean_frames"],
    CALIBRATION_FRAMES
)

coverage["coverage_percent"] = (
    CALIBRATION_FRAMES
    / coverage["mean_frames"]
    * 100
)

print()
print(
    coverage.to_string(
        index=False
    )
)

print()
print("=" * 70)
print("WHOLE-RECORDING vs 1800-FRAME CALIBRATION")
print("=" * 70)

comparison = []

for driver in sorted(WHOLE_RESULTS.keys()):

    whole = WHOLE_RESULTS[driver]

    causal = CALIBRATED_RESULTS[driver]

    change = causal - whole

    comparison.append({
        "driver": driver,
        "whole_recording_bacc": whole,
        "1800_frame_bacc": causal,
        "change": change,
        "change_percentage_points": change * 100
    })


comparison_df = pd.DataFrame(
    comparison
)

print()
print(
    comparison_df.to_string(
        index=False
    )
)

whole_mean = np.mean(
    list(WHOLE_RESULTS.values())
)

causal_mean = np.mean(
    list(CALIBRATED_RESULTS.values())
)

mean_change = causal_mean - whole_mean

print()
print("=" * 70)
print("SUMMARY")
print("=" * 70)

print()
print(
    f"Whole-recording mean BAcc : "
    f"{whole_mean:.4f}"
)

print(
    f"1800-frame mean BAcc      : "
    f"{causal_mean:.4f}"
)

print(
    f"Improvement               : "
    f"{mean_change:+.4f}"
)

print(
    f"Improvement (points)      : "
    f"{mean_change * 100:+.2f}"
)

stream_lengths.to_csv(
    "paper_revision_stream_lengths.csv",
    index=False
)

comparison_df.to_csv(
    "paper_revision_causal_driver_comparison.csv",
    index=False
)

coverage.to_csv(
    "paper_revision_calibration_coverage.csv",
    index=False
)

print()
print("Saved:")
print("paper_revision_stream_lengths.csv")
print("paper_revision_causal_driver_comparison.csv")
print("paper_revision_calibration_coverage.csv")