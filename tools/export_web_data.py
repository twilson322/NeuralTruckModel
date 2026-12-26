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
    "beliefs",
    "timing",
    "page",
)
GUARDS = {
    "textbook": "Textbook formula, average load",
    "average": "Network with range, average load",
    "blind": "Network, estimates the load",
    "bounds": "Network with range, estimates the load",
    "told": "Network with range, told the load",
}
AHEAD = 19  # place of 2 s in the accuracy study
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


def first_failure(results):
    """The lowest heavy load with which a guard that assumes the average height goes over."""
    return next(row["height"] for row in results.loads if row["average"]["over_limit"] > 0)


def check_claims(results):
    average, blind, bounds, textbook, told = (
        guard(results, name) for name in ("average", "blind", "bounds", "textbook", "told")
    )
    require(bounds["over_limit"] == 0, "the guard with bounds now goes over the limit")
    require(min(row["over_limit"] for row in (average, blind)) > 0.03, "the others are safe too")
    require(textbook["tipped"] > 0.1, "the formula no longer tips the truck")
    require(abs(bounds["speed"] / told["speed"] - 1) < 0.05, "finding out now costs speed")
    require(promise_miss(results) < 0.055, "the bounds no longer hold what they promise")
    network = results.accuracy["guarded"]["network"][AHEAD]
    require(network < 0.6 * results.accuracy["guarded"]["textbook"][AHEAD], "the formula caught up")
    require(
        all(row["finds_out"]["over_limit"] == 0 for row in results.loads),
        "a high load now takes the guard over the limit",
    )
    require(results.loads[-1]["height"] > max(results.page["load"]["heights"]), "nothing is beyond")
    require(results.beliefs["above"] > 0.9, "the guard often plans for too little")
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
            "Speed control",
            "Roads over the limit",
            "Time over it",
            "Roads with a side lifted",
            "Rolled over",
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
        "yLabel": "Average error, points of load transfer",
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
        ["Target share of predictions", "Share inside the range"],
        [
            [percent(wanted), percent(held, 1)]
            for wanted, held in zip(promises["wanted"], promises["held"], strict=True)
        ],
    )


def beliefs_chart(results):
    """The height that the guard plans for on three roads, over the first half minute."""
    rows, step = results.beliefs["rows"], results.beliefs["step"]
    shown = range(0, round(30 / step), 5)
    return {
        "type": "line",
        "x": [round(k * step, 1) for k in shown],
        "xLabel": "Seconds of driving",
        "yLabel": "Height the controller assumes, m",
        "digits": 2,
        "xDigits": 0,
        "series": [
            {
                "name": f"Load at {row['height']:.1f} m",
                "y": [round(row["planned"][k], 3) for k in shown],
            }
            for row in rows
        ],
        "xTicks": [0, 5, 10, 15, 20, 25, 30],
        "yRange": [1.6, 2.7],
        "yTicks": [1.6, 1.8, 2.0, 2.2, 2.4, 2.6],
    }


def loads_table(results):
    return table(
        [
            "Height of the load's center",
            "Over the limit, assumes average",
            "Over the limit, estimates",
            "Speed, estimates",
        ],
        [
            [
                f"{row['height']:.1f} m",
                percent(row["average"]["over_limit"]),
                percent(row["finds_out"]["over_limit"]),
                f"{3.6 * row['finds_out']['speed']:.0f} km/h",
            ]
            for row in results.loads
        ],
    )


def data_table(results):
    return table(
        ["Drives", "Minutes", "Average error over 5 s"],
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


def speed_cost(results):
    """How the guard's speed compares with that of one that is told its load, in words."""
    change = 3.6 * (guard(results, "bounds")["speed"] - guard(results, "told")["speed"])
    return f"{abs(change):.1f} km/h {'faster' if change > 0 else 'slower'}"


def numbers_for_text(results):
    accuracy, promises = results.accuracy["guarded"], results.promises
    few, enough, many = (results.less_data[k] for k in (0, ENOUGH, -1))
    load, beliefs = results.page["load"], results.beliefs
    over = {name: percent(guard(results, name)["over_limit"]) for name in GUARDS}
    return {
        "roads": str(guard(results, "bounds")["roads"]),
        "overBounds": over["bounds"],
        "overAverage": over["average"],
        "overBlind": over["blind"],
        "overTextbook": over["textbook"],
        "tippedTextbook": percent(guard(results, "textbook")["tipped"]),
        "speedCost": speed_cost(results),
        "beliefRoom": f"{100 * beliefs['room']:.0f}",
        "beliefAbove": percent(beliefs["above"]),
        "averageFails": f"{first_failure(results):.1f}",
        "beyond": f"{results.loads[-1]['height']:.1f}",
        "held": percent(promises["used"]),
        "checks": str(promises["checks"]),
        "whole": str(promises["whole"]),
        "reckless": percent(promises["reckless"]),
        "promiseMiss": f"{100 * promise_miss(results):.0f}",
        "decision": f"{1000 * results.timing['decision']:.1f}",
        "exact": f"{1000 * results.timing['exact']:.0f}",
        "hours": f"{results.network['hours']:.0f}",
        "networkMiss": f"{100 * accuracy['network'][AHEAD]:.1f}",
        "formulaMiss": f"{100 * accuracy['textbook'][AHEAD]:.1f}",
        "lightest": f"{load['masses'][0] / 1000:.0f}",
        "heaviest": f"{load['masses'][1] / 1000:.0f}",
        "lowest": f"{load['heights'][0]:g}",
        "highest": f"{load['heights'][1]:g}",
        "enoughMinutes": f"{60 * enough['hours']:.0f}",
        "enoughMiss": f"{100 * enough['error']:.1f}",
        "manyHours": f"{many['hours']:.0f}",
        "fewMiss": f"{100 * few['error']:.1f}",
        "manyMiss": f"{100 * many['error']:.1f}",
    }


def scenes(results):
    page = results.page
    return {
        "sizes": page["truck"],
        "truck": page["truck"],
        "load": page["load"],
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
        "beliefs": beliefs_chart(results),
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
