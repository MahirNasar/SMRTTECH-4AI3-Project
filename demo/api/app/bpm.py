"""BPM hidden clue, for DISPLAY ONLY in the demo. Neither model ever reads it (they were trained and frozen without it,
and the one-time M9 test evaluation was completed before this demo existed).

Same metric as cnn/src/nbacnn/evaluate.py: the BPM gap between two players = mean |BPM_a - BPM_b| over the ages at
which both had a qualified season (undefined if they share no age). Lower = more similar careers."""
import numpy as np, pandas as pd
from nbacnn.schema import N_AGES, FIRST_AGE

class BpmTable:
    def __init__(self, path, ids):
        clue = pd.read_csv(path)
        index = {pid: i for i, pid in enumerate(ids)}
        self.B = np.full((len(ids), N_AGES), np.nan)                 # BPM by age (NaN = no qualified season)
        self.season = np.full((len(ids), N_AGES), np.nan)
        for pid, age, bpm, season in zip(clue.player_id, clue.age, clue.bpm, clue.season):
            if pid in index and FIRST_AGE <= age < FIRST_AGE + N_AGES:
                self.B[index[pid], age - FIRST_AGE] = bpm
                self.season[index[pid], age - FIRST_AGE] = season

    def curve(self, i):
        return [{"age": FIRST_AGE + a, "bpm": round(float(self.B[i, a]), 2)}
                for a in range(N_AGES) if not np.isnan(self.B[i, a])]

    def career_mean(self, i):
        return round(float(np.nanmean(self.B[i])), 2)

    def years(self, i):
        s = self.season[i][~np.isnan(self.season[i])]
        return (int(s.min()), int(s.max())) if len(s) else (None, None)

    def gaps_to_all(self, i):
        """BPM gap from player i to every player (NaN where no shared age), and the number of shared ages."""
        d = np.abs(self.B - self.B[i])                                 # NaN unless both played that age
        shared = (~np.isnan(d)).sum(1)
        with np.errstate(invalid="ignore"):
            gaps = np.where(shared > 0, np.nansum(d, 1) / np.maximum(shared, 1), np.nan)
        gaps[i], shared[i] = np.nan, 0
        return gaps, shared

    def baseline(self, gaps, pool):
        """Expected gap of a random player from `pool` (boolean mask), over players who share an age."""
        g = gaps[pool & ~np.isnan(gaps)]
        return (round(float(g.mean()), 3), int(len(g))) if len(g) else (None, 0)
