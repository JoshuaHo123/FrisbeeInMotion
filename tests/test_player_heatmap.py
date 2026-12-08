import numpy as np

from frisbee_in_motion.player_heatmap import team_occupancy


def test_team_heatmap_normalizes_each_team_and_ignores_off_field_positions():
    teams = [
        {'id': 'a', 'label': 'Team A', 'roster_ids': [1]},
        {'id': 'b', 'label': 'Team B', 'roster_ids': [2]},
    ]
    frames = [
        {'frame': 0, 'players': [
            {'track_id': 1, 'field_xy': [1, 1], 'within_field': True},
            {'track_id': 2, 'field_xy': [4, 6], 'within_field': True},
        ]},
        {'frame': 1, 'players': [
            {'track_id': 1, 'field_xy': [4, 6], 'within_field': True},
            {'track_id': 2, 'field_xy': [9, 6], 'within_field': False},
        ]},
    ]
    x_edges, y_edges, (a, b) = team_occupancy(frames, teams, length=7.5, width=5)
    np.testing.assert_array_equal(x_edges, [0, 2.5, 5])
    np.testing.assert_array_equal(y_edges, [0, 2.5, 5, 7.5])
    assert a[2] == 2 and b[2] == 1
    np.testing.assert_array_equal(a[1], [[50, 0, 0], [0, 0, 50]])
    np.testing.assert_array_equal(b[1], [[0, 0, 0], [0, 0, 100]])
