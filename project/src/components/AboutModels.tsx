import { CNN_COLOR, KNN_COLOR } from "@/components/Comparison";
import { fmt } from "@/utils/format";
import type { About } from "@/types";

function Row({ label, value, ci, color, strong }: { label: string; value: string; ci?: string; color?: string; strong?: boolean }) {
  return (
    <tr className="border-b border-slate-800 last:border-0">
      <td className="py-1.5 pr-3 text-slate-300">
        <span className="flex items-center gap-1.5">
          {color && <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: color }} />}
          <span className={strong ? "font-semibold text-white" : ""}>{label}</span>
        </span>
      </td>
      <td className="py-1.5 pr-3 text-right font-semibold tabular-nums text-white">{value}</td>
      <td className="py-1.5 text-right tabular-nums text-slate-500">{ci ?? ""}</td>
    </tr>
  );
}

export function AboutModels({ about }: { about: About }) {
  const t = about.test_set;
  const ci = (x: { ci_lo: number; ci_hi: number }) => `${fmt(x.ci_lo)} to ${fmt(x.ci_hi)}`;
  return (
    <section id="about" className="mx-auto max-w-6xl px-4 sm:px-6 pb-20">
      <h3 className="mb-4 text-lg font-semibold">About the two models</h3>
      <div className="grid gap-4 lg:grid-cols-3">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 text-sm text-slate-300">
          <p className="mb-2 flex items-center gap-2 font-semibold text-white">
            <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: CNN_COLOR }} /> Frozen CNN
          </p>
          <p className="mb-2 text-slate-400">
            A small convolutional network trained by contrastive learning (match each player's odd and even seasons).
            The {about.cnn.seeds} final training runs (seeds) are frozen: {about.cnn.weights_per_seed.toLocaleString()} fixed
            weights each, run with NumPy, no training code.
          </p>
          <ul className="space-y-1 text-xs text-slate-400">
            <li>All 1,207 players embedded at start-up in {about.cnn.embed_all_players_seconds} s</li>
            <li>Max difference vs. the original PyTorch models: {about.cnn.self_check_max_abs_diff.toExponential(1)}</li>
            <li>Frozen {about.cnn.frozen_at.slice(0, 10)} from commit {about.cnn.source_commit}</li>
          </ul>
        </div>
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 text-sm text-slate-300">
          <p className="mb-2 flex items-center gap-2 font-semibold text-white">
            <span className="inline-block h-2.5 w-2.5 rounded-full" style={{ background: KNN_COLOR }} /> KNN baseline
          </p>
          <p className="mb-2 text-slate-400">
            Each player is a list of {about.knn.features} hand-picked career features (season stats, position, debut age,
            shot zones), compared by {about.knn.similarity} similarity. It has {about.knn.parameters} learned parameters.
          </p>
          <p className="text-xs text-slate-400">
            Both models search all 1,207 players and never see BPM. BPM is only used on this page to check their picks.
          </p>
        </div>
        <div className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5 text-sm">
          <p className="mb-1 font-semibold text-white">Final test result ({t.players} test players, run once)</p>
          <p className="mb-2 text-xs text-slate-400">Average BPM gap to the top-5 (lower is better), 95% CI</p>
          <table className="w-full text-xs">
            <tbody>
              <Row label="CNN, 5 seeds" value={`${fmt(t.cnn_mean)} ± ${fmt(t.cnn_std)}`} color={CNN_COLOR} strong />
              <Row label="CNN ensemble" value={fmt(t.ensemble.mean)} ci={ci(t.ensemble)} color={CNN_COLOR} />
              <Row label="KNN" value={fmt(t.knn.mean)} ci={ci(t.knn)} color={KNN_COLOR} />
              <Row label="Same position" value={fmt(t.same_position.mean)} ci={ci(t.same_position)} />
              <Row label="Random" value={fmt(t.random.mean)} ci={ci(t.random)} />
            </tbody>
          </table>
          <p className="mt-2 text-xs text-slate-400">
            CNN − KNN: <span className="font-semibold text-white">{fmt(t.cnn_minus_knn.mean)}</span> (95% CI {ci(t.cnn_minus_knn)}):
            the CNN's matches are slightly closer on average.
          </p>
        </div>
      </div>
    </section>
  );
}
