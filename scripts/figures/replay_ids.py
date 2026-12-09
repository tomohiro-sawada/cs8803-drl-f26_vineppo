"""Stable replay IDs and display names used by the report."""

REPLAY_LABELS = {
    "full-s43-i200": "Full critic, seed 43, 200 x 128",
    "rank16-s43-i200": "Rank 16, seed 43, 200 x 128",
    "rank16-s42-i200": "Rank 16, seed 42, 200 x 128",
    "rank64-s42-i200": "Rank 64, seed 42, 200 x 128",
    "rank256-s42-i200": "Rank 256, seed 42, 200 x 128",
    "full-s42-i650": "Full critic, seed 42, 650 x 512",
    "rank16-s42-i650": "Rank 16, seed 42, 650 x 512",
}


def by_id(data):
    aliases = {label: name for name, label in REPLAY_LABELS.items()}
    aliases.update(
        {
            label.removesuffix(", 200 x 128"): name
            for name, label in REPLAY_LABELS.items()
            if name.endswith("i200")
        }
    )
    replays = {}
    for key, result in data.get("value_replay", {}).items():
        name = aliases.get(key, key)
        assert name in REPLAY_LABELS and name not in replays, key
        assert isinstance(result, dict) and all(
            result[estimator]["by_depth"] and "explained_variance" in result[estimator]
            for estimator in ("critic", "mc_1", "mc_3", "mc_9")
        ), f"Invalid replay {key}"
        replays[name] = result
    return replays
