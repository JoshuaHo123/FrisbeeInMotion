import numpy as np

from frisbee_in_motion.player_movement import MotionTrails, project_players


def test_project_players_uses_box_bottom_center_and_keeps_unavailable_positions():
    players = [
        {'track_id': 1, 'bbox_xyxy': [4, 10, 12, 18]},
        {'track_id': 2, 'bbox_xyxy': [70, 10, 80, 18]},
    ]
    transform = np.array([[0.5, 0, 1], [0, 0.5, 2], [0, 0, 1]])
    first, second = project_players(players, transform, (0, 0), length=110, width=30)
    assert first['foot_xy'] == [8, 18]
    assert first['field_xy'] == [5, 11]
    assert first['within_field']
    assert second['field_xy'] == [38.5, 11]
    assert not second['within_field']
    unavailable = project_players(players[:1], None, None, length=110, width=30)[0]
    assert unavailable['field_xy'] is None
    assert not unavailable['within_field']


def test_trails_and_velocity_restart_after_missing_frames_or_jumps():
    motion = MotionTrails(10, (110, 40))

    def update(index, x):
        player = {'track_id': 1, 'field_xy': [x, 10], 'within_field': True}
        motion.update(index, [player], anchor=1)
        return player

    for frame in range(4):
        player = update(frame, frame * 0.5)
    np.testing.assert_allclose(player['velocity_xy_per_second'], [5, 0], atol=1e-10)

    motion.update(4, [], anchor=1)
    assert update(5, 2.5)['velocity_xy_per_second'] is None
    assert len(motion.histories[1]) == 1

    update(6, 3)
    assert update(7, 10)['velocity_xy_per_second'] is None
    assert len(motion.histories[1]) == 1
