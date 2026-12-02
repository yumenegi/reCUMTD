"""Compact trajectory data for the dependency-free SVG player."""

import json
from importlib.resources import files
from string import Template

from sim.policies import POLICIES, POLICY_DESCRIPTIONS


def playback_data(
    calibration: dict,
    examples: dict,
    policy_labels: dict | None = None,
    policy_descriptions: dict | None = None,
) -> str:
    payload = {
        "stops": calibration["stop_ids"],
        "policies": {
            key: {
                "name": (policy_labels or {}).get(key, POLICIES[key]),
                "description": (policy_descriptions or {}).get(
                    key, POLICY_DESCRIPTIONS[key]
                ),
                "arrivals": result.arrivals.round(1).tolist(),
                "departures": result.departures.round(1).tolist(),
                "holds": result.holds.round(1).tolist(),
            }
            for key, result in examples.items()
        },
    }
    return json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c")


def render_playback(
    calibration: dict,
    examples: dict,
    policy_labels: dict | None = None,
    policy_descriptions: dict | None = None,
) -> str:
    resources = files("sim").joinpath("templates")
    return Template(resources.joinpath("playback.html").read_text()).substitute(
        data=playback_data(calibration, examples, policy_labels, policy_descriptions),
        script=resources.joinpath("playback.js").read_text(),
    )
