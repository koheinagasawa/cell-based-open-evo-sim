import pytest

from experiments.body_observation.birth_profile import verify_profiles


def test_birth_without_later_update_is_inconclusive():
    seed = {"id": "seed", "profile": 0, "age": 0, "raw_output": None}
    child = {**seed, "id": "bud", "profile": 1}
    frames = [{"time": 0, "cells": [seed]}, {"time": 1, "cells": [seed, child]}]
    events = [
        {
            "event": "birth",
            "status": "born",
            "control_interval": 0,
            "child_id": "bud",
            "parent_id": "seed",
            "child_profile": 1,
        }
    ]
    assert verify_profiles(frames, events, 1)["status"] == "no_post_birth_update"
    assert verify_profiles(frames[:1], [], 1)["status"] == "no_birth"
    frames.append(
        {"time": 2, "cells": [seed, {**child, "age": 1, "raw_output": [0] * 8}]}
    )
    assert verify_profiles(frames, events, 1)["status"] == "confirmed"
    frames[-1]["cells"][1]["profile"] = 0
    with pytest.raises(ValueError, match="profile"):
        verify_profiles(frames, events, 1)
