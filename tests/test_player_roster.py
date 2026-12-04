import numpy as np

from frisbee_in_motion.player_roster import Observation, RosterSlot, merge_observations, roster_players


def observation(raw_id, x, color):
    box = np.array([x - 7, 40, x + 7, 80], dtype=float)
    raw = {'track_id': raw_id, 'bbox_xyxy': box.tolist(), 'confidence': 0.9}
    return Observation(raw, box, np.array([x, 60.0]), 40.0, np.array(color, dtype=float))


def slot(last, velocity=(0, 0)):
    return RosterSlot(last, 10, np.array(velocity, dtype=float), last.appearance, last.track_keys)


def test_roster_reconnects_a_new_raw_id_and_drops_an_extra_box():
    blue = observation(8, 50, (1, 0))
    white = observation(9, 120, (0, 1))
    roster = [slot(blue, velocity=(3, 0)), slot(white)]
    proposals = [
        observation(42, 62, (1, 0)),
        observation(9, 120, (0, 1)),
        observation(99, 170, (1, 0)),
    ]

    assert roster_players(roster, [], 11, fps=30) == []
    tracks = roster_players(roster, proposals, 14, fps=30)
    assert [(track['track_id'], track['source_track_id']) for track in tracks] == [(1, 42), (2, 9)]


def test_roster_leaves_an_ambiguous_reconnect_unlabeled():
    roster = [
        slot(observation(8, 55, (1, 0))),
        slot(observation(9, 65, (1, 0))),
    ]
    detection = observation(42, 60, (1, 0))
    unassigned = []
    assert roster_players(roster, [detection], 12, fps=30, unassigned=unassigned) == []
    assert unassigned == [{'bbox_xyxy': detection.raw['bbox_xyxy'], 'confidence': 0.9}]


def test_recovery_box_keeps_the_existing_identity_across_sources():
    original = observation(8, 50, (1, 0))
    duplicate = observation(32, 50, (1, 0))
    duplicate.keys = (('recovery', 32),)
    later = observation(32, 52, (1, 0))
    later.keys = duplicate.keys
    roster = [slot(original)]

    combined = merge_observations([observation(8, 50, (1, 0))], [duplicate])
    assert len(combined) == 1
    assert roster_players(roster, combined, 11, fps=30)[0]['source_track_id'] == 8
    recovered = roster_players(roster, [later], 12, fps=30)
    assert [(track['track_id'], track['source_track_origin']) for track in recovered] == [(1, 'recovery')]


def test_a_clipped_primary_box_uses_the_complete_recovery_box():
    primary = observation(8, 50, (1, 0))
    primary.box[3] = 52
    primary.height = 12
    recovery = observation(32, 50, (1, 0))
    recovery.keys = (('recovery', 32),)

    combined = merge_observations([primary], [recovery])

    assert len(combined) == 1
    assert combined[0].height == 40
    assert combined[0].track_keys == (('recovery', 32), ('primary', 8))


def test_crossing_players_do_not_inherit_each_others_raw_ids():
    dark, light = np.array([0.94, 0.0, 0.11]), np.array([0.02, 0.76, 0.91])
    black_player = slot(observation(8, 52, (1, 0)))
    white_player = slot(observation(9, 68, (1, 0)))
    black_player.jersey = dark.copy()
    white_player.jersey = light.copy()
    black_after_crossing = observation(9, 64, (1, 0))
    white_after_crossing = observation(8, 56, (1, 0))
    black_after_crossing.jersey = dark.copy()
    white_after_crossing.jersey = light.copy()

    tracks = roster_players(
        [black_player, white_player], [black_after_crossing, white_after_crossing], 11, fps=30
    )
    assert [(track['track_id'], track['source_track_id']) for track in tracks] == [(1, 9), (2, 8)]
    np.testing.assert_array_equal(black_player.jersey, dark)
    np.testing.assert_array_equal(white_player.jersey, light)


def test_field_trajectory_breaks_a_tie_between_same_uniform_players():
    first = slot(observation(8, 52, (1, 0)))
    second = slot(observation(9, 68, (1, 0)))
    for offset, player in ((10, first), (30, second)):
        for frame in range(7, 11):
            player.field_history.append((frame, np.array([offset + 0.2 * (frame - 10), 10]), 4))

    left = observation(8, 56, (1, 0))
    right = observation(9, 64, (1, 0))
    left.field_xy, right.field_xy = np.array([30.2, 10]), np.array([10.2, 10])
    left.field_anchor = right.field_anchor = 4
    tracks = roster_players([first, second], [left, right], 11, fps=30, field_length=110)
    assert [(track['track_id'], track['source_track_id']) for track in tracks] == [(1, 9), (2, 8)]


def test_field_motion_falls_back_when_anchor_changes():
    player = slot(observation(8, 52, (1, 0)))
    candidate = observation(8, 54, (1, 0))
    for frame in range(7, 11):
        player.field_history.append((frame, np.array([10 + 0.2 * (frame - 10), 10]), 4))
    candidate.field_xy, candidate.field_anchor = np.array([30.2, 10]), 6
    assert player.cost(candidate, 11, 30, True, 110) == player.cost(candidate, 11, 30, True)
