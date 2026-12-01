import { useEffect, useMemo, useRef, useState } from "react";
import { Search, X } from "lucide-react";
import { careerSpan, searchPlayers } from "@/utils/format";
import type { PlayerCard } from "@/types";

interface SearchBarProps {
  players: PlayerCard[];
  onSelectPlayer: (player: PlayerCard) => void;
}

export function SearchBar({ players, onSelectPlayer }: SearchBarProps) {
  const [query, setQuery] = useState("");
  const [open, setOpen] = useState(false);
  const [highlighted, setHighlighted] = useState(-1);
  const containerRef = useRef<HTMLDivElement>(null);
  const results = useMemo(() => searchPlayers(players, query), [players, query]);

  useEffect(() => {
    function handleClickOutside(e: MouseEvent) {
      if (containerRef.current && !containerRef.current.contains(e.target as Node)) setOpen(false);
    }
    document.addEventListener("mousedown", handleClickOutside);
    return () => document.removeEventListener("mousedown", handleClickOutside);
  }, []);

  function select(player: PlayerCard) {
    onSelectPlayer(player);
    setQuery("");
    setOpen(false);
    setHighlighted(-1);
  }

  function handleKeyDown(e: React.KeyboardEvent) {
    if (!open || results.length === 0) return;
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setHighlighted((i) => (i + 1) % results.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setHighlighted((i) => (i - 1 + results.length) % results.length);
    } else if (e.key === "Enter") {
      e.preventDefault();
      select(results[Math.max(highlighted, 0)]);
    } else if (e.key === "Escape") {
      setOpen(false);
    }
  }

  const showEmpty = open && query.trim().length >= 2 && results.length === 0;

  return (
    <div ref={containerRef} className="relative w-full max-w-xl">
      <div className="relative">
        <Search className="absolute left-4 top-1/2 -translate-y-1/2 h-5 w-5 text-slate-400" />
        <input
          type="text"
          value={query}
          onChange={(e) => {
            setQuery(e.target.value);
            setOpen(true);
            setHighlighted(-1);
          }}
          onKeyDown={handleKeyDown}
          onFocus={() => setOpen(true)}
          placeholder={players.length ? `Search ${players.length.toLocaleString()} NBA players...` : "Loading players..."}
          aria-label="Search for a player"
          disabled={!players.length}
          className="w-full rounded-xl border border-slate-700 bg-slate-800/80 py-3.5 pl-12 pr-10 text-base text-white placeholder-slate-500 outline-none transition-all duration-200 focus:border-orange-500/70 focus:ring-2 focus:ring-orange-500/30 disabled:opacity-60"
        />
        {query && (
          <button
            onClick={() => {
              setQuery("");
              setOpen(false);
            }}
            aria-label="Clear search"
            className="absolute right-3 top-1/2 -translate-y-1/2 text-slate-400 hover:text-white transition-colors"
          >
            <X className="h-5 w-5" />
          </button>
        )}
      </div>

      {open && results.length > 0 && (
        <ul className="absolute z-50 mt-2 w-full overflow-hidden rounded-xl border border-slate-700 bg-slate-800 shadow-2xl shadow-black/50 max-h-80 overflow-y-auto">
          {results.map((player, idx) => (
            <li
              key={player.id}
              onMouseDown={() => select(player)}
              onMouseEnter={() => setHighlighted(idx)}
              className={`flex items-center gap-3 px-4 py-3 cursor-pointer transition-colors ${
                highlighted === idx ? "bg-orange-500/20" : "hover:bg-slate-700/50"
              }`}
            >
              <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-orange-500 to-orange-700 text-sm font-bold text-white">
                {player.position}
              </div>
              <div className="flex-1 min-w-0">
                <p className="text-sm font-semibold text-white truncate">{player.name}</p>
                <p className="text-xs text-slate-400">
                  {player.position_name} · {careerSpan(player)} · {player.seasons} qualified seasons
                </p>
              </div>
            </li>
          ))}
        </ul>
      )}

      {showEmpty && (
        <div className="absolute z-50 mt-2 w-full rounded-xl border border-slate-700 bg-slate-800 px-4 py-6 text-center shadow-2xl shadow-black/50">
          <p className="text-sm text-slate-400">No players found for "{query}"</p>
        </div>
      )}
    </div>
  );
}
