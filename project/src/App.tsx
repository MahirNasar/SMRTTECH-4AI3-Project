import { useCallback, useEffect, useState } from "react";
import { SearchBar } from "@/components/SearchBar";
import { Comparison } from "@/components/Comparison";
import { AboutModels } from "@/components/AboutModels";
import { fetchAbout, fetchComparison, fetchPlayers } from "@/api";
import type { About, CnnModel, Comparison as ComparisonData, PlayerCard } from "@/types";

const SUGGESTED = ["piercpa01", "curryst01", "duncati01", "howardw01", "jamesle01", "jokicni01"];

function readHash(): { id: string | null; cnn: CnnModel } {
  const params = new URLSearchParams(window.location.hash.slice(1));
  const cnn = (params.get("cnn") as CnnModel) || "ensemble";
  return { id: params.get("player"), cnn };
}

function App() {
  const [players, setPlayers] = useState<PlayerCard[]>([]);
  const [about, setAbout] = useState<About | null>(null);
  const [selected, setSelected] = useState<string | null>(() => readHash().id);
  const [cnnModel, setCnnModel] = useState<CnnModel>(() => readHash().cnn);
  const [data, setData] = useState<ComparisonData | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([fetchPlayers(), fetchAbout()])
      .then(([p, a]) => {
        setPlayers(p);
        setAbout(a);
      })
      .catch((e: Error) => setError(`Can't reach the model server (${e.message}). Is the API running?`));
  }, []);

  useEffect(() => {
    if (!selected) return;
    window.location.hash = `player=${selected}&cnn=${cnnModel}`;
    let cancelled = false;
    setLoading(true);
    fetchComparison(selected, cnnModel)
      .then((d) => {
        if (!cancelled) {
          setData(d);
          setError(null);
        }
      })
      .catch((e: Error) => !cancelled && setError(e.message))
      .finally(() => !cancelled && setLoading(false));
    return () => {
      cancelled = true;
    };
  }, [selected, cnnModel]);

  const select = useCallback((id: string) => {
    setSelected(id);
    document.getElementById("results")?.scrollIntoView({ behavior: "smooth", block: "start" });
  }, []);

  const byId = new Map(players.map((p) => [p.id, p]));

  return (
    <div className="min-h-screen bg-slate-950 text-white">
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(ellipse_at_top,rgba(234,88,12,0.08),transparent_55%)]" />
      <div className="pointer-events-none fixed inset-0 bg-[radial-gradient(ellipse_at_bottom_left,rgba(30,58,138,0.06),transparent_50%)]" />

      <div
        className="relative z-10 bg-[url('/court-background.svg')] bg-[length:170%_170%] bg-[center_top] bg-no-repeat sm:bg-[length:125%_150%]"
        style={{ backgroundColor: "#020617", backgroundBlendMode: "soft-light" }}
      >
        <header className="border-b border-slate-800/80 backdrop-blur-sm bg-slate-950/60 sticky top-0 z-30">
          <div className="mx-auto max-w-6xl px-4 sm:px-6 py-4 flex items-center justify-between">
            <div className="flex items-center gap-2.5">
              <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-gradient-to-br from-orange-500 to-orange-700">
                <svg viewBox="0 0 24 24" fill="none" className="h-5 w-5 text-white" stroke="currentColor" strokeWidth="2">
                  <circle cx="12" cy="12" r="10" />
                  <path d="M5 12h14M12 5v14" />
                </svg>
              </div>
              <div>
                <h1 className="font-display text-xl font-bold tracking-tight">DoppelPläyer</h1>
                <p className="text-[10px] text-slate-500 -mt-0.5">CNN vs KNN player comparison · SMRTTECH 4AI3</p>
              </div>
            </div>
            <a href="#about" onClick={(e) => { e.preventDefault(); document.getElementById("about")?.scrollIntoView({ behavior: "smooth" }); }}
               className="text-xs font-medium text-slate-400 hover:text-orange-400 transition-colors">
              About the models
            </a>
          </div>
        </header>

        <section className="mx-auto max-w-6xl px-4 sm:px-6 pt-14 sm:pt-20 pb-10">
          <div className="text-center max-w-2xl mx-auto mb-8">
            <div className="inline-flex items-center gap-2 rounded-full border border-slate-800 bg-slate-900/60 px-3 py-1 text-xs text-slate-400 mb-6 animate-fadeIn">
              <span className={`h-1.5 w-1.5 rounded-full ${error ? "bg-red-500" : "bg-orange-500 animate-pulse"}`} />
              {error && !players.length ? "model server offline" : `${players.length.toLocaleString()} players · 2 models loaded`}
            </div>
            <h2 className="font-display text-5xl sm:text-6xl font-bold tracking-tight leading-none mb-4 animate-fadeIn" style={{ animationDelay: "80ms" }}>
              <span className="typing-title">
                Find Similar{" "}
                <span className="bg-gradient-to-r from-orange-500 to-orange-300 bg-clip-text text-transparent">NBA Players</span>
              </span>
            </h2>
            <p className="text-slate-400 text-base sm:text-lg leading-relaxed animate-fadeIn" style={{ animationDelay: "160ms" }}>
              Pick a player and see the 5 most similar players according to a deep-learning model (CNN) and a classic
              one (KNN), then check both against a hidden clue neither model ever saw: BPM.
            </p>
          </div>

          <div className="flex justify-center animate-fadeIn" style={{ animationDelay: "240ms" }}>
            <SearchBar players={players} onSelectPlayer={(p) => select(p.id)} />
          </div>
          {players.length > 0 && (
            <div className="mt-4 flex flex-wrap justify-center gap-2 animate-fadeIn" style={{ animationDelay: "320ms" }}>
              <span className="text-xs text-slate-500 self-center">Try:</span>
              {SUGGESTED.filter((id) => byId.has(id)).map((id) => (
                <button key={id} onClick={() => select(id)}
                        className="rounded-full border border-slate-700 bg-slate-900/60 px-3 py-1 text-xs text-slate-300 hover:border-orange-500/60 hover:text-white transition-colors">
                  {byId.get(id)!.name}
                </button>
              ))}
            </div>
          )}
          {error && (
            <p className="mx-auto mt-6 max-w-xl rounded-lg border border-red-900 bg-red-950/40 px-4 py-3 text-center text-sm text-red-200">{error}</p>
          )}
        </section>

        <section id="results" className="mx-auto max-w-6xl px-4 sm:px-6 pb-16 scroll-mt-20">
          {data ? (
            <Comparison data={data} cnnModel={cnnModel} onCnnModel={setCnnModel} onSelectPlayer={select} loading={loading} />
          ) : (
            selected && loading && <p className="text-center text-sm text-slate-400">Running both models...</p>
          )}
        </section>

        {about && <AboutModels about={about} />}
      </div>
    </div>
  );
}

export default App;
