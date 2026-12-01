import type { About, CnnModel, Comparison, PlayerCard } from "@/types";

async function get<T>(path: string): Promise<T> {
  const res = await fetch(path);
  if (!res.ok) {
    throw new Error(`${res.status} ${res.statusText} for ${path}`);
  }
  return res.json() as Promise<T>;
}

export const fetchPlayers = () => get<PlayerCard[]>("/api/players");
export const fetchAbout = () => get<About>("/api/about");
export const fetchComparison = (playerId: string, cnn: CnnModel) =>
  get<Comparison>(`/api/compare/${encodeURIComponent(playerId)}?cnn=${cnn}`);
