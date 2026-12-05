"""LeRobot clip paths and training source metadata shared by writers and readers."""


def clip_paths(root, i):
    chunk, ep = f"chunk-{i // 1000:03d}", f"episode_{i:06d}"
    return {
        "parquet": root / "data" / chunk / f"{ep}.parquet",
        **{
            k: root / "videos" / chunk / f"observation.images.{k}" / f"{ep}.mp4"
            for k in ("ego", "wrist")
        },
    }


def training_source(row):
    return {
        "source_id": row["source_id"],
        "station_offset": row["station_offset"],
        "recovery": row["recovery_frames"] > 0,
    }


def training_sources(episodes):
    return {row["source_sha256"]: training_source(row) for row in episodes}
