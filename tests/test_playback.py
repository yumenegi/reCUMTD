import json

from sim.model import Scenario, simulate
from sim.playback import playback_data


def test_playback_uses_simulated_events_and_safe_inline_json(line):
    result = simulate(line, Scenario(), "headway", 42, (2,))
    line["stop_ids"][0] = "</script>"
    raw = playback_data(line, {"headway": result})
    assert "</script>" not in raw
    payload = json.loads(raw)
    assert payload["stops"][0] == "</script>"
    assert (
        payload["policies"]["headway"]["departures"]
        == result.departures.round(1).tolist()
    )
    assert payload["policies"]["headway"]["holds"] == result.holds.round(1).tolist()
