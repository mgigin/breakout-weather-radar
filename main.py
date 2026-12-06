#!/usr/bin/env python3
"""Breakout Weather Radar.

Reads snapshot files, estimates which small games are gathering enough
momentum to cross a much larger audience threshold, and writes a short
ranked list for each snapshot.  Standard library only.
"""

import json
import math
import os
import sys


MEANS = (
    -3.350028, -3.334926, -1.928243, 4.728957, 4.704186,
    0.521258, 1.380974, 0.65837, 0.027106, 4.704186,
    1.06101, 1.189615, 5.822653, 2.797832, 1.124412,
)
SCALES = (
    1.665047, 1.64903, 2.068201, 1.591148, 1.558413,
    0.296769, 0.765048, 0.21494, 0.099432, 1.558413,
    0.474481, 0.847166, 1.593446, 7.552849, 5.304099,
)
WEIGHTS = (
    0.202353, 0.252151, 0.703352, 0.289604, 0.122358,
    0.596335, 0.278294, 0.697067, 0.948285, 0.122358,
    -0.488091, 0.575228, 0.598448, -1.202715, -1.190384,
)
INTERCEPT = -4.263518408547252
TARGET_VISITS = 100000.0
ELIGIBLE_LIMIT = 25000.0


def _is_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _optional_number(game, field):
    value = game.get(field)
    if value is None:
        return 0.0
    if not _is_number(value):
        raise ValueError(field)
    return float(value)


def _clean_game(raw):
    if not isinstance(raw, dict) or "id" not in raw:
        raise ValueError("game")
    game_id = raw["id"]
    if isinstance(game_id, bool) or not isinstance(game_id, (str, int, float)):
        raise ValueError("id")
    if isinstance(game_id, float) and not math.isfinite(game_id):
        raise ValueError("id")
    if not _is_number(raw.get("visits")):
        raise ValueError("visits")
    visits = float(raw["visits"])
    daily_raw = raw.get("daily_visits")
    if not isinstance(daily_raw, list) or not daily_raw:
        raise ValueError("daily_visits")
    if any(not _is_number(day) or float(day) < 0 for day in daily_raw):
        raise ValueError("daily_visits")
    if visits < 0:
        raise ValueError("visits")
    return {
        "id": game_id,
        "visits": visits,
        "favorites": _optional_number(raw, "favorites"),
        "session": _optional_number(raw, "avg_session_min"),
        "age": _optional_number(raw, "days_since_release"),
        "daily": [float(day) for day in daily_raw],
    }


def _id_key(game_id):
    if isinstance(game_id, (int, float)):
        return (0, float(game_id), "")
    return (1, 0.0, str(game_id))


def _median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return 1.0
    middle = count // 2
    if count % 2:
        return ordered[middle]
    return 0.5 * (ordered[middle - 1] + ordered[middle])


def _clip(value, low, high):
    return low if value < low else high if value > high else value


def _slope(points):
    """Least-squares slope for points already paired with x positions."""
    count = len(points)
    if count < 2:
        return 0.0
    mean_x = sum(point[0] for point in points) / count
    mean_y = sum(point[1] for point in points) / count
    denom = sum((point[0] - mean_x) ** 2 for point in points)
    if denom == 0:
        return 0.0
    numer = sum(
        (point[0] - mean_x) * (point[1] - mean_y) for point in points
    )
    return numer / denom


def _percentiles(values):
    count = len(values)
    if count <= 1:
        return [0.5] * count
    order = sorted(range(count), key=lambda i: (values[i], i))
    result = [0.0] * count
    for position, index in enumerate(order):
        result[index] = position / (count - 1)
    return result


def _platform_gate(games):
    first3 = sum(sum(game["daily"][:3]) for game in games)
    last3 = sum(sum(game["daily"][-3:]) for game in games)
    first7 = sum(sum(game["daily"][:7]) for game in games)
    last7 = sum(sum(game["daily"][-7:]) for game in games)
    growth3 = (last3 / 3.0) / max(first3 / 3.0, 1.0)
    if first7 > 0:
        growth7 = (last7 - first7) / first7
    else:
        growth7 = 1.0 if last7 > 0 else 0.0
    if growth3 < 1.08 and growth7 < 0.07:
        return None, growth3
    if growth3 < 1.28:
        keep = 2
    elif growth3 < 1.48:
        keep = 5
    else:
        keep = 10
    return keep, growth3


def _drift_curve(games):
    established = [g for g in games if g["visits"] >= ELIGIBLE_LIMIT]
    curve = []
    for step in range(1, 14):
        ratios = []
        for game in established:
            daily = game["daily"]
            if len(daily) > step and daily[step - 1] > 0:
                ratios.append(daily[step] / daily[step - 1])
        curve.append(_median(ratios))
    return curve


def _excess_pair(daily, drift):
    total = 0.0
    recent = 0.0
    for step in range(1, min(14, len(daily))):
        previous = daily[step - 1]
        if previous <= 0:
            continue
        excess = daily[step] / previous - drift[step - 1]
        total += excess
        if step >= 11:
            recent += excess
    return total, recent


def _feature_row(game, drift):
    daily = game["daily"]
    visits = game["visits"]
    last_day = daily[-1]
    last3 = sum(daily[-3:])
    mean3 = last3 / 3.0
    first3 = sum(daily[:3])
    gap = TARGET_VISITS - visits
    peak = max(daily)

    active_recent = sum(1 for day in daily[-3:] if day > 0)
    recent_rate = last3 / active_recent if active_recent else 0.0

    if first3 > 0 and last3 > 0:
        daily_ratio = (mean3 / (first3 / 3.0)) ** (1.0 / 11.0)
    else:
        daily_ratio = 1.0
    daily_ratio = _clip(daily_ratio, 0.90, 1.30)
    if daily_ratio == 1.0:
        projected = mean3 * 30.0
    else:
        projected = (
            mean3 * daily_ratio * (daily_ratio ** 30 - 1.0)
            / (daily_ratio - 1.0)
        )

    nonzero_logs = [
        (float(index), math.log1p(day))
        for index, day in enumerate(day for day in daily if day != 0)
    ]
    active_slope = _slope(nonzero_logs) if len(nonzero_logs) >= 2 else 0.0

    if len(daily) >= 3 and daily[-3] > 0:
        step_ratio = daily[-2] / daily[-3]
    elif len(daily) >= 3 and daily[-2] > 0:
        step_ratio = 2.0
    else:
        step_ratio = 0.0
    step_ratio = _clip(step_ratio, 0.0, 4.0)

    previous_day = daily[-2] if len(daily) >= 2 else 0.0
    final_jump = _clip(last_day / max(previous_day, 1.0), 0.0, 5.0)

    excess_total, excess_recent = _excess_pair(daily, drift)
    log_mean3 = math.log1p(mean3)

    return (
        math.log(max(last_day * 30.0, 1e-9) / gap),
        math.log(max(recent_rate * 30.0, 1e-9) / gap),
        math.log(max(visits + projected, 1.0) / TARGET_VISITS),
        math.log1p(last_day),
        log_mean3,
        game["favorites"] / visits * 10.0 if visits else 0.0,
        game["session"] / 10.0 if game["session"] else 0.0,
        mean3 / peak if peak else 0.0,
        active_slope,
        log_mean3,
        step_ratio,
        final_jump,
        math.log1p(last3),
        excess_total,
        excess_recent,
    )


def _linear_score(features):
    total = INTERCEPT
    for value, mean, scale, weight in zip(
        features, MEANS, SCALES, WEIGHTS
    ):
        total += weight * (value - mean) / scale
    return total


def _hazard(game, platform_slope):
    daily = game["daily"]
    mean3 = sum(daily[-3:]) / 3.0
    if mean3 <= 0:
        return 0.0

    week = [math.log1p(day) for day in daily[-7:]]
    count = len(week)
    if count < 3:
        slope = 0.0
        residual_scale = 0.5
        slope_error = 1.0
    else:
        mean_x = (count - 1) / 2.0
        mean_y = sum(week) / count
        sxx = sum((index - mean_x) ** 2 for index in range(count))
        slope = _slope(
            [(float(index), value) for index, value in enumerate(week)]
        )
        intercept = mean_y - slope * mean_x
        residual_ss = sum(
            (value - (intercept + slope * index)) ** 2
            for index, value in enumerate(week)
        )
        residual_scale = math.sqrt(residual_ss / max(1, count - 2))
        slope_error = residual_scale / math.sqrt(sxx)

    precision = 1.0 / (slope_error ** 2 + 1e-12)
    prior_precision = 100.0
    shrunk_slope = (
        slope * precision + platform_slope * prior_precision
    ) / (precision + prior_precision)
    shrunk_slope = _clip(shrunk_slope, -0.6, 0.6)

    projected_total = 0.0
    accumulated_decay = 0.0
    decay_power = 1.0
    for _ in range(30):
        accumulated_decay += decay_power
        projected_total += mean3 * math.exp(shrunk_slope * accumulated_decay)
        decay_power *= 0.99

    spread = math.sqrt(max(residual_scale, 0.05) ** 2 * 8.0 + 0.0625)
    gap = TARGET_VISITS - game["visits"]
    z_value = (math.log(projected_total) - math.log(max(gap, 1.0))) / spread
    return 0.5 * (1.0 + math.erf(z_value / math.sqrt(2.0)))


def _is_faded_spike(game):
    daily = game["daily"]
    if len(daily) < 4:
        return False
    peak = max(daily)
    without_peak = list(daily)
    without_peak.remove(peak)
    baseline = max(_median(without_peak), 1.0)
    return peak > 3.0 * baseline and sum(daily[-3:]) < 0.5 * peak


def _isolated_peak(game):
    daily = game["daily"]
    peak = max(daily)
    index = daily.index(peak)
    neighbours = []
    if index > 0:
        neighbours.append(daily[index - 1])
    if index + 1 < len(daily):
        neighbours.append(daily[index + 1])
    if not neighbours:
        return False
    neighbour_median = _median(neighbours)
    if neighbour_median == 0:
        ratio = math.inf if peak > 0 else 1.0
    else:
        ratio = peak / neighbour_median
    return ratio > 2.0


def _legacy_scores(eligible):
    """Rank-sum component kept as a small stabilising vote."""
    scores = {}
    pool = []
    for game in eligible:
        if _is_faded_spike(game):
            scores[id(game)] = -1.0
        else:
            pool.append(game)

    tracks = {"new": [], "mature": []}
    for game in pool:
        daily = game["daily"]
        first3 = sum(daily[:3])
        last3 = sum(daily[-3:])
        first7 = sum(daily[:7])
        last7 = sum(daily[-7:])
        columns = {
            "need": (
                (last3 / 3.0) * 30.0 / (TARGET_VISITS - game["visits"])
                if last3 > 0 else 0.0
            ),
            "last3": last3,
            "growth": last7 / first7 if first7 > 0 else 0.0,
            "favshare": (
                game["favorites"] / game["visits"] if game["visits"] else 0.0
            ),
            "session": game["session"],
            "youth": -max(1.0, game["age"]),
        }
        track_name = "new" if first3 == 0 else "mature"
        tracks[track_name].append((game, columns))

    weighted_columns = {
        "new": (("need", 2), ("last3", 1), ("favshare", 2), ("session", 2)),
        "mature": (
            ("growth", 2), ("need", 2), ("favshare", 1),
            ("session", 1), ("youth", 1),
        ),
    }
    for track_name, entries in tracks.items():
        if not entries:
            continue
        rank_sums = {id(game): 0.0 for game, _ in entries}
        for column, weight in weighted_columns[track_name]:
            ordered = sorted(
                entries,
                key=lambda entry: (
                    -entry[1][column], _id_key(entry[0]["id"])
                ),
            )
            for position, (game, _) in enumerate(ordered):
                rank_sums[id(game)] += weight * position
        ordered = sorted(
            entries,
            key=lambda entry: (
                rank_sums[id(entry[0])], _id_key(entry[0]["id"])
            ),
        )
        denominator = max(len(ordered) - 1, 1)
        for position, (game, _) in enumerate(ordered):
            track_percentile = position / denominator
            if _isolated_peak(game):
                track_percentile = min(1.0, track_percentile + 0.25)
            scores[id(game)] = 1.0 - track_percentile
    return [scores[id(game)] for game in eligible]


def rank_snapshot(snapshot):
    if not isinstance(snapshot, dict) or not isinstance(
        snapshot.get("games"), list
    ):
        raise ValueError("snapshot")
    games = [_clean_game(raw) for raw in snapshot["games"]]
    keep, growth3 = _platform_gate(games)
    if keep is None:
        return []

    eligible = [game for game in games if game["visits"] < ELIGIBLE_LIMIT]
    if not eligible:
        return []

    platform_slope = (
        math.log(max(growth3, 1e-9)) / 11.0 if growth3 > 0 else 0.0
    )
    drift = _drift_curve(games)
    hazard_values = [_hazard(game, platform_slope) for game in eligible]
    linear_values = [
        _linear_score(_feature_row(game, drift)) for game in eligible
    ]
    legacy_values = _legacy_scores(eligible)

    hazard_pct = _percentiles(hazard_values)
    linear_pct = _percentiles(linear_values)
    legacy_pct = _percentiles(legacy_values)
    blended = [
        0.4 * hazard_pct[i] + 0.5 * linear_pct[i] + 0.1 * legacy_pct[i]
        for i in range(len(eligible))
    ]
    order = sorted(
        range(len(eligible)),
        key=lambda i: (-blended[i], _id_key(eligible[i]["id"])),
    )
    return [eligible[i]["id"] for i in order[:keep]]


def _process_file(source_path, target_path):
    try:
        with open(source_path, "r", encoding="utf-8") as handle:
            snapshot = json.load(handle)
        ranked = rank_snapshot(snapshot)
    except Exception:
        ranked = []
    with open(target_path, "w", encoding="utf-8") as handle:
        json.dump({"ranked": ranked}, handle, separators=(",", ":"))
        handle.write("\n")


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    try:
        os.makedirs(output_dir, exist_ok=True)
        names = sorted(os.listdir(input_dir))
    except Exception:
        return 0
    for name in names:
        if not name.endswith(".in"):
            continue
        source_path = os.path.join(input_dir, name)
        if not os.path.isfile(source_path):
            continue
        target_path = os.path.join(output_dir, name[:-3] + ".out")
        try:
            _process_file(source_path, target_path)
        except Exception:
            try:
                with open(target_path, "w", encoding="utf-8") as handle:
                    handle.write('{"ranked":[]}\n')
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
