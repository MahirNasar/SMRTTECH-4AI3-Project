// Shapes returned by the demo API (demo/api/app/main.py).

export type Split = "train" | "val" | "test";
export type CnnModel = "ensemble" | "seed0" | "seed1" | "seed2" | "seed3" | "seed4";

export interface PlayerCard {
  id: string;
  name: string;
  split: Split;
  position: string;
  position_name: string;
  seasons: number;
  first_age: number;
  last_age: number;
  first_season: number | null;
  last_season: number | null;
}

export interface BpmPoint {
  age: number;
  bpm: number;
}

export interface Neighbour extends PlayerCard {
  rank: number;
  similarity: number;
  bpm_gap: number | null;
  shared_ages: number;
  career_bpm: number;
  bpm_curve: BpmPoint[];
  seed_votes?: number;
}

export interface ModelResult {
  label: string;
  neighbours: Neighbour[];
  mean_bpm_gap: number | null;
  coverage: number;
  ms: number;
  model?: CnnModel;
}

export interface Comparison {
  player: PlayerCard & { career_bpm: number; bpm_curve: BpmPoint[] };
  cnn: ModelResult;
  knn: ModelResult;
  baselines: {
    random: { mean_bpm_gap: number | null; players: number };
    same_position: { mean_bpm_gap: number | null; players: number };
  };
  shared_picks: string[];
}

interface Ci {
  mean: number;
  ci_lo: number;
  ci_hi: number;
}

export interface About {
  cnn: {
    seeds: number;
    weights_per_seed: number;
    frozen_at: string;
    source_commit: string;
    checkpoints_sha256: Record<string, string>;
    self_check_max_abs_diff: number;
    embed_all_players_seconds: number;
  };
  knn: { features: number; similarity: string; parameters: number };
  test_set: {
    players: number;
    cnn_mean: number;
    cnn_std: number;
    ensemble: Ci;
    knn: Ci;
    random: Ci;
    same_position: Ci;
    cnn_minus_knn: Ci;
  };
}
