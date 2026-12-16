"""Orient lines by WT continuity, endpoint voting and extended-posture checks."""

import numpy as np

from .tracing import align, length, runs


def endpoint_distances(points, shape):
    center = np.array(shape[::-1]) / 2
    return np.linalg.norm(points[:, (0, -1)] - center, axis=2)


def orient(points, shape, typical_length, from_wt):
    valid = np.isfinite(points).all(axis=(1, 2))
    ordered = points.copy()
    chord = np.linalg.norm(points[:, 0] - points[:, -1], axis=1)
    lengths = length(points)
    # Include open S-shaped poses. A nearly straight-line cutoff misses these
    # between two consecutive folds and can leave an entire run reversed.
    extended = ((chord >= .5 * lengths) & (lengths >= .8 * typical_length)
                & (lengths <= 1.2 * typical_length))
    corrected = np.zeros(len(points), bool)
    switches = np.zeros(len(points), bool)
    votes = []
    for start, end in runs(valid):
        lines = align(points[start:end])
        distances = endpoint_distances(lines, shape)
        first = int((distances[:, 0] < distances[:, 1]).sum())
        last = int((distances[:, 0] > distances[:, 1]).sum())
        votes.append(dict(start=int(start), end_exclusive=int(end),
                          first_nearer=first, last_nearer=last))
        if last > first:
            lines = lines[:, ::-1].copy()
            distances = distances[:, ::-1]

        # A single wrong correspondence in a fold reverses the whole suffix.
        # Adjacent lines are already WT-aligned. If two extended poses disagree,
        # put the required change at the least costly correspondence between them.
        evidence = extended[start:end] & (distances[:, 0] != distances[:, 1])
        anchors = np.flatnonzero(evidence)
        if anchors.size:
            opposite = distances[anchors, 0] > distances[anchors, 1]
            transitions = np.flatnonzero(opposite[1:] != opposite[:-1])
            for index in transitions:
                left, right = anchors[index:index+2]
                prev, curr = lines[left:right], lines[left+1:right+1]
                same = np.square(curr - prev).sum(axis=(1, 2))
                reverse = np.square(curr - prev[:, ::-1]).sum(axis=(1, 2))
                penalty = reverse - same
                repaired = from_wt[start+left:start+right+1]
                near_gap = repaired[1:] | repaired[:-1]
                if near_gap.any():
                    penalty[~near_gap] = np.inf
                cut = start + left + 1 + int(np.argmin(penalty))
                switches[cut] = True
            change = (np.cumsum(switches[start:end]) % 2 == 1) ^ opposite[0]
            corrected[start:end] = change
            lines[change] = lines[change, ::-1]
        ordered[start:end] = lines
    return ordered, extended, corrected, switches, votes
