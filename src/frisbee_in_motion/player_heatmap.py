"""Compare where the two teams spent tracked player-time on the field."""

import json
import math
from pathlib import Path

import numpy as np


CELL_SIZE = 2.5


def team_occupancy(frames, teams, length, width):
    """Return a normalized field grid and the observation count for each team."""
    if len(teams) != 2 or len({team['id'] for team in teams}) != 2:
        raise ValueError('Provide two distinct teams')
    owners = {}
    for team in teams:
        if not team['roster_ids']:
            raise ValueError('Each team needs at least one roster ID')
        for track_id in team['roster_ids']:
            if track_id in owners:
                raise ValueError(f'Roster ID {track_id} is listed more than once')
            owners[track_id] = team['id']

    points = {team['id']: [] for team in teams}
    for row in frames:
        for player in row['players']:
            if not player['within_field']:
                continue
            track_id = player['track_id']
            if track_id not in owners:
                raise ValueError(f'Roster ID {track_id} has no team label')
            x, y = player['field_xy']
            if not (0 <= x <= width and 0 <= y <= length):
                raise ValueError(f'Frame {row["frame"]} has an invalid field position')
            points[owners[track_id]].append((x, y))

    x_edges = np.linspace(0, width, math.ceil(width / CELL_SIZE) + 1)
    y_edges = np.linspace(0, length, math.ceil(length / CELL_SIZE) + 1)
    maps = []
    for team in teams:
        positions = points[team['id']]
        if not positions:
            raise ValueError(f'No on-field positions for {team["label"]}')
        x, y = np.asarray(positions).T
        counts, _, _ = np.histogram2d(x, y, bins=(x_edges, y_edges))
        maps.append((team['label'], 100 * counts / len(positions), len(positions)))
    return x_edges, y_edges, maps


def plot_team_heatmap(movement, team_labels, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    movement = json.loads(Path(movement).read_text())
    labels = json.loads(Path(team_labels).read_text())
    output = Path(output)
    if output.suffix.lower() != '.png':
        raise ValueError('Heatmap output must be a PNG')
    if movement.get('version') != 1 or labels.get('version') != 1:
        raise ValueError('Expected version 1 movement and team-label JSON')
    if any(movement.get(key) != labels.get(key) for key in ('source', 'player_tracks')):
        raise ValueError('Team labels do not match the player tracks in the movement report')
    frames = movement['frames']
    if not movement['start_frame'] <= labels['anchor_frame'] <= movement['end_frame']:
        raise ValueError('Team label anchor is outside the movement report')

    field = movement['field']
    length, width, end_zone = field['length'], field['width'], field['end_zone']
    fps = movement['fps']
    if not all(math.isfinite(value) for value in (length, width, end_zone, fps)):
        raise ValueError('Field dimensions and frame rate must be finite')
    if min(width, fps) <= 0 or not 0 < end_zone < length / 2:
        raise ValueError('Use a positive field width and FPS and valid end-zone dimensions')
    x_edges, y_edges, maps = team_occupancy(frames, labels['teams'], length, width)
    maximum = max(float(values.max()) for _, values, _ in maps)

    figure = Figure(figsize=(12, 4.85), facecolor='#f6f7f3')
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 2)
    figure.subplots_adjust(left=0.055, right=0.945, top=0.76, bottom=0.29, wspace=0.12)
    figure.suptitle('Team movement heatmaps', x=0.055, y=0.956, ha='left',
                    fontsize=24, fontweight='bold', color='#142321')
    figure.text(0.055, 0.855,
                f'{len(frames) / fps:.1f} seconds of play  |  Clip frames {movement["start_frame"]}–{movement["end_frame"]}',
                fontsize=11, color='#405551')

    for axis, (label, values, count) in zip(axes, maps, strict=True):
        mesh = axis.pcolormesh(y_edges, x_edges, values, cmap='inferno', vmin=0, vmax=maximum, shading='flat')
        axis.set_aspect('equal')
        axis.set_axis_off()
        axis.set_title(f'{label}  |  {count / fps:.1f} tracked player-seconds',
                       loc='left', fontsize=12, fontweight='bold', pad=10, color='#142321')
        for goal in (end_zone, length - end_zone):
            axis.axvline(goal, color='white', lw=0.9, alpha=0.75)
        axis.plot([0, length, length, 0, 0], [0, 0, width, width, 0], color='#68817a', lw=1.1)
        axis.set_xlim(0, length)
        axis.set_ylim(0, width)

    color_axis = figure.add_axes((0.30, 0.232, 0.40, 0.027))
    colorbar = figure.colorbar(mesh, cax=color_axis, orientation='horizontal')
    colorbar.set_label('Share of each team’s tracked player-time per cell (%)', fontsize=10, color='#405551')
    colorbar.ax.tick_params(labelsize=9, colors='#405551')
    colorbar.outline.set_visible(False)
    figure.text(0.055, 0.065,
                'Same scale for both teams. Each cell uses estimated on-field positions from numbered players.',
                fontsize=10, color='#405551')

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('xb') as file:
        figure.savefig(file, format='png', dpi=180, facecolor=figure.get_facecolor())
    print(f'Saved team movement heatmaps to {output}')
