import { useMemo, useState } from "react";
import { BrainCircuit, Ruler } from "lucide-react";
import { BpmChart } from "@/components/BpmChart";
import { careerSpan, fmt, SPLIT_LABEL } from "@/utils/format";
import type { CnnModel, Comparison as ComparisonData, ModelResult, Neighbour } from "@/types";

export const CNN_COLOR = "#338ced";
export const KNN_COLOR = "#e76624";

const CNN_OPTIONS: { value: CnnModel; label: string }[] = [
  { value: "ensemble", label: "Ensemble" },
  { value: "seed0", label: "Seed 0" },
  { value: "seed1", label: "Seed 1" },
  { value: "seed2", label: "Seed 2" },
  { value: "seed3", label: "Seed 3" },
  { value: "seed4", label: "Seed 4" },
];

interface Props {
  data: ComparisonData;
  cnnModel: CnnModel;
  onCnnModel: (m: CnnModel) => void;
  onSelectPlayer: (id: string) => void;
  loading: boolean;
}

function Tile({ label, value, note, color, best }: { label: string; value: number | null; note: string; color?: string; best?: boolean }) {
  return (
    <div className={`rounded-xl border px-4 py-3 ${best ? "border-emerald-500/50 bg-emerald-500/5" : "border-slate-800 bg-slate-900/60"}`}>
      <p className="flex items-center gap-1.5 text-xs text-slate-400">
        {color && <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: color }} />}
        {label}
      </p>
      <p className="mt-1 text-2xl font-bold tabular-nums text-white">{fmt(value)}</p>
      <p className="text-[11px] text-slate-500">
        {best && <span className="mr-1 font-semibold text-emerald-400">Closest ·</span>}
        {note}
      </p>
    </div>
  );
}

function NeighbourList({ result, color, other, highlightId, onHighlight, onSelectPlayer }: {
  result: ModelResult; color: string; other: Set<string>; highlightId: string | null;
  onHighlight: (id: string | null) => void; onSelectPlayer: (id: string) => void;
}) {
  return (
    <ol className="space-y-2">
      {result.neighbours.map((n: Neighbour) => (
        <li key={n.id}>
          <button
            onClick={() => onSelectPlayer(n.id)}
            onMouseEnter={() => onHighlight(n.id)}
            onMouseLeave={() => onHighlight(null)}
            onFocus={() => onHighlight(n.id)}
            onBlur={() => onHighlight(null)}
            className={`group flex w-full items-center gap-3 rounded-xl border px-3 py-2.5 text-left transition-colors ${
              highlightId === n.id ? "border-slate-500 bg-slate-800/80" : "border-slate-800 bg-slate-900/50 hover:border-slate-600"
            }`}
          >
            <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-sm font-bold text-white" style={{ background: color }}>
              {n.rank}
            </span>
            <span className="min-w-0 flex-1">
              <span className="flex items-center gap-2">
                <span className="truncate text-sm font-semibold text-white group-hover:underline">{n.name}</span>
                {other.has(n.id) && (
                  <span className="shrink-0 rounded-full border border-slate-600 px-1.5 text-[10px] text-slate-300">both models</span>
                )}
              </span>
              <span className="block truncate text-xs text-slate-400">
                {n.position} · {careerSpan(n)}
                {n.seed_votes !== undefined && ` · ${n.seed_votes}/5 seeds`}
              </span>
            </span>
            <span className="shrink-0 text-right">
              <span className="block text-sm font-semibold tabular-nums text-white">{fmt(n.bpm_gap)}</span>
              <span className="block text-[10px] text-slate-500">
                {n.bpm_gap === null ? "no shared ages" : `BPM gap · ${n.shared_ages} ${n.shared_ages === 1 ? "age" : "ages"}`}
              </span>
            </span>
            <span className="hidden w-14 shrink-0 text-right sm:block" title="Cosine similarity inside this model. Not comparable between the two models: each measures closeness in its own 32 numbers.">
              <span className="block text-sm tabular-nums text-slate-300">{(n.similarity * 100).toFixed(1)}%</span>
              <span className="block text-[10px] text-slate-500">similarity</span>
            </span>
          </button>
        </li>
      ))}
    </ol>
  );
}

export function Comparison({ data, cnnModel, onCnnModel, onSelectPlayer, loading }: Props) {
  const [highlightId, setHighlightId] = useState<string | null>(null);
  const { player, cnn, knn, baselines } = data;
  const shared = useMemo(() => new Set(data.shared_picks), [data.shared_picks]);

  const { xDomain, yDomain } = useMemo(() => {
    const pts = [player.bpm_curve, ...cnn.neighbours.map((n) => n.bpm_curve), ...knn.neighbours.map((n) => n.bpm_curve)].flat();
    const ages = pts.map((p) => p.age), vals = pts.map((p) => p.bpm);
    return {
      xDomain: [Math.min(...ages), Math.max(...ages)] as [number, number],
      yDomain: [Math.floor(Math.min(-2, ...vals)) - 1, Math.ceil(Math.max(2, ...vals)) + 1] as [number, number],
    };
  }, [player, cnn, knn]);

  const c = cnn.mean_bpm_gap, k = knn.mean_bpm_gap;
  // "Closest" only when both models have a score: with no shared ages there is nothing to compare
  const cnnBest = c !== null && k !== null && c < k;
  const knnBest = c !== null && k !== null && k < c;
  const toSeries = (r: ModelResult) => r.neighbours.map((n) => ({ id: n.id, name: n.name, curve: n.bpm_curve }));
  const query = { id: player.id, name: player.name, curve: player.bpm_curve };

  return (
    <div className={`space-y-6 transition-opacity ${loading ? "opacity-60" : ""}`}>
      <div className="rounded-2xl border border-slate-800 bg-slate-900/60 backdrop-blur-sm overflow-hidden">
        <div className="flex flex-col gap-4 bg-gradient-to-r from-orange-600/20 to-transparent px-6 py-5 sm:flex-row sm:items-center">
          <div className="flex h-16 w-16 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-orange-500 to-orange-700 text-xl font-black text-white">
            {player.position}
          </div>
          <div className="min-w-0 flex-1">
            <h3 className="font-display text-3xl font-bold leading-none text-white">{player.name}</h3>
            <p className="mt-1 text-sm text-slate-300">
              {player.position_name} · {careerSpan(player)} · {player.seasons} qualified seasons (ages {player.first_age}–{player.last_age})
            </p>
            <p className="mt-1 text-xs text-slate-400">
              {SPLIT_LABEL[player.split]}
              {player.split === "test" && " (one of the 182 players in the one-time final test)"}
              {" · "}career BPM {player.career_bpm > 0 ? "+" : ""}{fmt(player.career_bpm, 1)}
            </p>
          </div>
          <div className="shrink-0">
            <p className="mb-1 text-[11px] text-slate-400">CNN model</p>
            <div className="flex flex-wrap gap-1 rounded-lg border border-slate-700 bg-slate-900 p-1" role="radiogroup" aria-label="CNN model">
              {CNN_OPTIONS.map((o) => (
                <button
                  key={o.value}
                  role="radio"
                  aria-checked={cnnModel === o.value}
                  onClick={() => onCnnModel(o.value)}
                  className={`rounded-md px-2.5 py-1 text-xs font-medium transition-colors ${
                    cnnModel === o.value ? "bg-slate-200 text-slate-900" : "text-slate-400 hover:text-white"
                  }`}
                >
                  {o.label}
                </button>
              ))}
            </div>
          </div>
        </div>
      </div>

      <section>
        <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
          <h4 className="text-sm font-semibold uppercase tracking-wider text-slate-300">BPM hidden clue for {player.name}</h4>
          <p className="text-xs text-slate-500">Average BPM gap to the matches at the ages both played. Lower = more similar careers. Neither model ever saw BPM.</p>
        </div>
        <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
          <Tile label={cnn.label} value={c} color={CNN_COLOR} best={cnnBest} note={c === null ? "no match played at the same ages" : `${Math.round(cnn.coverage * 5)}/5 matches share an age`} />
          <Tile label={knn.label} value={k} color={KNN_COLOR} best={knnBest} note={k === null ? "no match played at the same ages" : `${Math.round(knn.coverage * 5)}/5 matches share an age`} />
          <Tile label="Random player" value={baselines.random.mean_bpm_gap} note={`average over ${baselines.random.players.toLocaleString()} players`} />
          <Tile label="Same-position player" value={baselines.same_position.mean_bpm_gap} note={`average over ${baselines.same_position.players} ${player.position}s`} />
        </div>
      </section>

      <div className="grid gap-6 lg:grid-cols-2">
        {([
          { r: cnn, color: CNN_COLOR, icon: BrainCircuit, other: knn, blurb: "Learned 32-number summary of the career grid + shot chart, run live by the frozen network." },
          { r: knn, color: KNN_COLOR, icon: Ruler, other: cnn, blurb: "Hand-picked 32 career features, compared directly. Nothing is learned." },
        ] as const).map(({ r, color, icon: Icon, other, blurb }) => (
          <section key={r.label} className="rounded-2xl border border-slate-800 bg-slate-900/40 p-4 sm:p-5">
            <div className="mb-3 flex items-start justify-between gap-3">
              <div>
                <h4 className="flex items-center gap-2 text-base font-semibold text-white">
                  <Icon className="h-4 w-4" style={{ color }} /> {r.label}
                </h4>
                <p className="text-xs text-slate-400">{blurb}</p>
              </div>
              <span className="shrink-0 rounded-full bg-slate-800 px-2 py-0.5 text-[10px] tabular-nums text-slate-400">{r.ms} ms</span>
            </div>
            <NeighbourList result={r} color={color} other={new Set(other.neighbours.map((n) => n.id).filter((id) => shared.has(id)))}
                           highlightId={highlightId} onHighlight={setHighlightId} onSelectPlayer={onSelectPlayer} />
            <div className="mt-4">
              <BpmChart title={`BPM by age: ${player.name} vs ${r.label.split(" · ")[0]} matches`} color={color} query={query}
                        neighbours={toSeries(r)} xDomain={xDomain} yDomain={yDomain} highlightId={highlightId} onHighlight={setHighlightId} />
            </div>
          </section>
        ))}
      </div>
      <p className="text-center text-xs text-slate-500">
        {data.shared_picks.length} of 5 matches picked by both models · click any match to compare that player
      </p>
    </div>
  );
}
