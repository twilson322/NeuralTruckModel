"""Writes the truck page's data, its registry entry and README.md from the saved studies.

    python3 tools/export_web_data.py <site page folder> <site projects.json>

Run from the repository root after the studies and the tests, whose output goes to
results/tests.txt. It stops if a study no longer supports a sentence in the templates.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from page_export import require, study, write

STUDIES = (
    "network",
    "accuracy",
    "promises",
    "guards",
    "loads",
    "less_data",
    "one_road",
    "timing",
    "page",
)
GUARDS = {
    "textbook": "Textbook formula",
    "blind": "Network, trusted blindly",
    "bounds": "Network and band",
    "learning": "Band that checks itself",
}
AHEAD = 19  # place of 2 s in the accuracy study
HIGH = 3  # place of the higher load that the text is about
ENOUGH = 1  # place of the data set after which more data does not help
WEIGHT_DIGITS = 5


def percent(share, digits=0):
    return f"{100 * share:.{digits}f}%"


def table(columns, rows):
    return {"type": "table", "columns": columns, "rows": rows}


def load_results():
    return SimpleNamespace(**{name: study(name) for name in STUDIES})


def guard(results, name):
    return next(row for row in results.guards if row["name"] == name)


def promise_miss(results):
    promises = results.promises
    return max(abs(w - h) for w, h in zip(promises["wanted"], promises["held"], strict=True))


def check_claims(results):
    blind, bounds, textbook = (guard(results, name) for name in ("blind", "bounds", "textbook"))
    require(bounds["over_limit"] == 0, "the guard with bounds now goes over the limit")
    require(min(blind["over_limit"], textbook["over_limit"]) > 0.9, "the others go over less often")
    require(abs(bounds["speed"] / blind["speed"] - 1) < 0.03, "the bounds now cost speed")
    require(promise_miss(results) < 0.055, "the bounds no longer hold what they promise")
    network = results.accuracy["guarded"]["network"][AHEAD]
    require(network < 0.6 * results.accuracy["guarded"]["textbook"][AHEAD], "the formula caught up")
    high = results.loads[HIGH]
    require(high["fixed"]["over_limit"] > 0.8, "the fixed bounds cope with a higher load")
    require(
        high["learning"]["time_over"] < 0.3 * high["fixed"]["time_over"],
        "checking itself no longer helps",
    )
    errors = [row["error"] for row in results.less_data]
    require(errors[ENOUGH] < 0.9 * errors[0], "the smallest data set is already enough")
    require(errors[-1] > 0.9 * errors[ENOUGH], "more data now helps")


def guards_table(results):
    rows = [
        [
            name,
            percent(row["over_limit"], 1),
            percent(row["time_over"], 1),
            percent(row["lifted"], 1),
            percent(row["tipped"], 1),
            f"{3.6 * row['speed']:.0f} km/h",
        ]
        for name, row in ((GUARDS[row["name"]], row) for row in results.guards)
    ]
    return table(
        [
            "Who picks the speed",
            "Roads over the limit",
            "Time over it",
            "Roads with a side lifted",
            "Tipped over",
            "Average speed",
        ],
        rows,
    )


def accuracy_chart(results):
    guarded = results.accuracy["guarded"]
    return {
        "type": "line",
        "x": results.accuracy["seconds"],
        "xLabel": "Seconds ahead",
        "yLabel": "Average miss, points of load transfer",
        "digits": 1,
        "xDigits": 1,
        "series": [
            {"name": "Formula", "y": [round(100 * v, 2) for v in guarded["textbook"]]},
            {"name": "Network", "y": [round(100 * v, 2) for v in guarded["network"]]},
        ],
        "xTicks": [0, 1, 2, 3, 4, 5],
    }


def promises_table(results):
    promises = results.promises
    return table(
        ["Promised share of forecasts", "Share that held"],
        [
            [percent(wanted), percent(held, 1)]
            for wanted, held in zip(promises["wanted"], promises["held"], strict=True)
        ],
    )


def road_chart(results):
    """Both drives at the same places along the road."""
    places = list(range(0, 640, 5))

    def at_places(drive):
        out, index = [], 0
        for place in places:
            while index + 1 < len(drive["along"]) and drive["along"][index + 1] < place:
                index += 1
            out.append(round(100 * drive["transfer"][index], 1))
        return out

    return {
        "type": "line",
        "x": places,
        "xLabel": "Meters along the road",
        "yLabel": "Weight moved to one side, %",
        "digits": 0,
        "xDigits": 0,
        "series": [
            {"name": "Trusted blindly", "y": at_places(results.one_road["blind"])},
            {"name": "With the band", "y": at_places(results.one_road["bounds"])},
            {"name": "Limit", "y": [80] * len(places)},
        ],
        "xTicks": [0, 100, 200, 300, 400, 500, 600],
        "yRange": [0, 100],
        "yTicks": [0, 20, 40, 60, 80, 100],
    }


def loads_table(results):
    return table(
        [
            "Height of the load's center",
            "Over the limit, fixed band",
            "Time over it",
            "Over the limit, checks itself",
            "Time over it",
        ],
        [
            [
                f"{row['height']:.2f} m",
                *[
                    percent(row[kind][value], digits)
                    for kind in ("fixed", "learning")
                    for value, digits in (("over_limit", 0), ("time_over", 1))
                ],
            ]
            for row in results.loads
        ],
    )


def data_table(results):
    return table(
        ["Drives", "Minutes", "Average miss over 5 s"],
        [
            [str(row["drives"]), f"{60 * row['hours']:.0f}", f"{100 * row['error']:.1f} points"]
            for row in results.less_data
        ],
    )


def timing_table(results):
    return table(
        ["Looking 5 s ahead for 8 pedal positions", "Time"],
        [
            ["Five networks", f"{1000 * results.timing['decision']:.1f} ms"],
            ["Exact equations of the simulated truck", f"{1000 * results.timing['exact']:.0f} ms"],
            ["Time between two decisions", "100 ms"],
        ],
    )


def numbers_for_text(results):
    blind, bounds, textbook = (guard(results, name) for name in ("blind", "bounds", "textbook"))
    accuracy, promises = results.accuracy["guarded"], results.promises
    change = 3.6 * (bounds["speed"] - blind["speed"])
    truck = results.page["truck"]
    high = results.loads[HIGH]
    few, enough, many = (results.less_data[k] for k in (0, ENOUGH, -1))
    if abs(change) < 0.5:
        speed_cost = "just as fast"
    else:
        speed_cost = f"{abs(change):.0f} km/h {'faster' if change > 0 else 'slower'}"
    return {
        "roads": str(bounds["roads"]),
        "overBounds": percent(bounds["over_limit"]),
        "overBlind": percent(blind["over_limit"]),
        "overTextbook": percent(textbook["over_limit"]),
        "speedBounds": f"{bounds['speed']:.1f}",
        "speedBlind": f"{blind['speed']:.1f}",
        "speedTextbook": f"{textbook['speed']:.1f}",
        "speedCost": speed_cost,
        "held": percent(promises["used"]),
        "checks": str(promises["checks"]),
        "reckless": percent(promises["reckless"]),
        "decision": f"{1000 * results.timing['decision']:.1f}",
        "exact": f"{1000 * results.timing['exact']:.0f}",
        "hours": f"{results.network['hours']:.0f}",
        "networkMiss": f"{100 * accuracy['network'][AHEAD]:.1f}",
        "formulaMiss": f"{100 * accuracy['textbook'][AHEAD]:.1f}",
        "mass": f"{(truck['tractorMass'] + truck['trailerMass']) / 1000:.1f}",
        "higherBy": f"{100 * (high['height'] - truck['trailerHeight']):.0f}",
        "highFixed": percent(high["fixed"]["over_limit"]),
        "highLearning": percent(high["learning"]["over_limit"]),
        "enoughMinutes": f"{60 * enough['hours']:.0f}",
        "enoughMiss": f"{100 * enough['error']:.1f}",
        "promiseMiss": f"{100 * promise_miss(results):.0f}",
        "manyHours": f"{many['hours']:.0f}",
        "fewMiss": f"{100 * few['error']:.1f}",
        "manyMiss": f"{100 * many['error']:.1f}",
    }


def scenes(results):
    page = results.page
    return {
        "sizes": page["truck"],
        "truck": page["truck"],
        "higherLoad": page["higher_load"],
        "sharePerG": page["share_per_g"],
        "road": [round(bend, 6) for bend in page["road"]],
        "opening": {
            "step": page["opening"]["step"],
            "curvature": [round(bend, 6) for bend in page["opening"]["curvature"]],
            "rows": [[round(value, 4) for value in row] for row in page["opening"]["rows"]],
        },
    }


def main(site_folder, registry_path):
    results = load_results()
    check_claims(results)
    charts = {
        "guards": guards_table(results),
        "accuracy": accuracy_chart(results),
        "promises": promises_table(results),
        "road": road_chart(results),
        "loads": loads_table(results),
        "data": data_table(results),
        "timing": timing_table(results),
    }
    write(
        "neural-truck-model",
        site_folder,
        registry_path,
        numbers_for_text(results),
        charts,
        scenes(results),
    )
    kept = json.loads(
        json.dumps(results.network), parse_float=lambda v: round(float(v), WEIGHT_DIGITS)
    )
    target = Path(site_folder) / "data/network.json"
    target.write_text(json.dumps(kept, separators=(",", ":")) + "\n")
    print(f"wrote {target} ({target.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:3]))
