import pytest

from experiments.body_observation.birth_profile import verify_profiles


def test_slot_comparison_uses_same_raw_vector_and_excludes_newborn_defaults():
    from experiments.body_observation.birth_profile import verify_commands

    cell = {
        "id": "bud",
        "age": 0,
        "profile": 1,
        "raw_output": None,
        "requested_contraction": 0,
    }
    frames = [{"time": 1, "cells": [cell]}]
    assert verify_commands(frames, 0) == []
    cell = {
        **cell,
        "age": 1,
        "raw_output": [3, 0, 0, 0, 0, 0, 0, 2],
        "requested_contraction": 1,
    }
    frames.append({"time": 2, "cells": [cell]})
    (row,) = verify_commands(frames, 0)
    assert row["slot_0_command"] == row["slot_7_command"] == 1
    cell["raw_output"][7] = -3
    (row,) = verify_commands(frames, 0)
    assert row["slot_0_command"] == 1 and row["slot_7_command"] == -1
    cell["profile"] = 0
    with pytest.raises(ValueError, match="command"):
        verify_commands(frames, 0)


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
