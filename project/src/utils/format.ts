import type { PlayerCard, Split } from "@/types";

export function levenshtein(a: string, b: string): number {
  const m = a.length;
  const n = b.length;
  if (m === 0) return n;
  if (n === 0) return m;
  const dp: number[][] = Array.from({ length: m + 1 }, () => new Array(n + 1).fill(0));
  for (let i = 0; i <= m; i++) dp[i][0] = i;
  for (let j = 0; j <= n; j++) dp[0][j] = j;
  for (let i = 1; i <= m; i++) {
    for (let j = 1; j <= n; j++) {
      const cost = a[i - 1] === b[j - 1] ? 0 : 1;
      dp[i][j] = Math.min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost);
    }
  }
  return dp[m][n];
}

const fold = (s: string) => s.normalize("NFD").replace(/[̀-ͯ]/g, "").toLowerCase();

/** Name search: substring matches first (accents ignored, so "jokic" finds Jokić), then close typos. */
export function searchPlayers(players: PlayerCard[], query: string, limit = 8): PlayerCard[] {
  const q = fold(query.trim());
  if (q.length < 2) return [];
  return players
    .map((p) => {
      const name = fold(p.name);
      if (name.startsWith(q)) return { p, d: -2 };
      if (name.split(" ").some((part) => part.startsWith(q))) return { p, d: -1 };
      if (name.includes(q)) return { p, d: 0 };
      const parts = name.split(" ").map((part) => levenshtein(q, part));
      return { p, d: Math.min(levenshtein(q, name), ...parts) };
    })
    .filter((r) => r.d <= 2)
    .sort((a, b) => a.d - b.d || b.p.seasons - a.p.seasons)
    .slice(0, limit)
    .map((r) => r.p);
}

/** Seasons are labelled by their end year: 1999 -> "1998-99". */
export function seasonLabel(endYear: number | null): string {
  if (endYear === null) return "?";
  return `${endYear - 1}–${String(endYear).slice(2)}`;
}

export function careerSpan(p: PlayerCard): string {
  return `${seasonLabel(p.first_season)} to ${seasonLabel(p.last_season)}`;
}

export const SPLIT_LABEL: Record<Split, string> = {
  train: "Training player",
  val: "Validation player",
  test: "Test player",
};

export const fmt = (x: number | null | undefined, digits = 2) =>
  x === null || x === undefined ? "–" : x.toFixed(digits);
