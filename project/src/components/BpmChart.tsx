import { useMemo, useRef, useState } from "react";
import type { BpmPoint } from "@/types";

export interface Series {
  id: string;
  name: string;
  curve: BpmPoint[];
}

interface BpmChartProps {
  title: string;
  color: string;
  query: Series;
  neighbours: Series[];
  xDomain: [number, number];
  yDomain: [number, number];
  highlightId: string | null;
  onHighlight: (id: string | null) => void;
}

const W = 520, H = 250, M = { l: 38, r: 12, t: 10, b: 30 };
const QUERY_COLOR = "#efefef";

/** Split a curve into runs of consecutive ages, so missing seasons show as gaps instead of straight lines. */
function segments(curve: BpmPoint[]): BpmPoint[][] {
  const out: BpmPoint[][] = [];
  for (const p of curve) {
    const last = out[out.length - 1];
    if (last && p.age === last[last.length - 1].age + 1) last.push(p);
    else out.push([p]);
  }
  return out;
}

export function BpmChart({ title, color, query, neighbours, xDomain, yDomain, highlightId, onHighlight }: BpmChartProps) {
  const svgRef = useRef<SVGSVGElement>(null);
  const [hoverAge, setHoverAge] = useState<number | null>(null);
  const [x0, x1] = xDomain, [y0, y1] = yDomain;
  const sx = (age: number) => M.l + ((age - x0) / Math.max(1, x1 - x0)) * (W - M.l - M.r);
  const sy = (bpm: number) => M.t + (1 - (bpm - y0) / (y1 - y0)) * (H - M.t - M.b);
  const path = (pts: BpmPoint[]) => pts.map((p, i) => `${i ? "L" : "M"}${sx(p.age).toFixed(1)},${sy(p.bpm).toFixed(1)}`).join("");

  const yTicks = useMemo(() => {
    const step = y1 - y0 > 16 ? 5 : y1 - y0 > 8 ? 4 : 2;
    const ticks: number[] = [];
    for (let v = Math.ceil(y0 / step) * step; v <= y1; v += step) ticks.push(v);
    return ticks;
  }, [y0, y1]);
  const xTicks = useMemo(() => {
    const ticks: number[] = [];
    for (let a = Math.ceil(x0 / 4) * 4; a <= x1; a += 4) ticks.push(a);
    return ticks;
  }, [x0, x1]);

  function onMove(e: React.MouseEvent<SVGSVGElement>) {
    const rect = svgRef.current!.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * W;
    const age = Math.round(x0 + ((x - M.l) / (W - M.l - M.r)) * (x1 - x0));
    setHoverAge(age >= x0 && age <= x1 ? age : null);
  }

  const at = (s: Series, age: number) => s.curve.find((p) => p.age === age)?.bpm;
  const tooltipRows =
    hoverAge === null
      ? []
      : [{ s: query, isQuery: true }, ...neighbours.map((s) => ({ s, isQuery: false }))]
          .map((r) => ({ ...r, v: at(r.s, hoverAge) }))
          .filter((r) => r.v !== undefined)
          .sort((a, b) => (b.v as number) - (a.v as number));
  const tipLeft = hoverAge !== null && sx(hoverAge) > W * 0.6;

  return (
    <figure className="relative">
      <figcaption className="mb-1 text-xs font-medium text-slate-300">{title}</figcaption>
      <svg
        ref={svgRef}
        viewBox={`0 0 ${W} ${H}`}
        className="w-full h-auto select-none"
        onMouseMove={onMove}
        onMouseLeave={() => setHoverAge(null)}
        role="img"
        aria-label={`${title}: BPM by age for ${query.name} and the model's 5 matches`}
      >
        {yTicks.map((v) => (
          <g key={v}>
            <line x1={M.l} x2={W - M.r} y1={sy(v)} y2={sy(v)} stroke={v === 0 ? "#64748b" : "#1e293b"}
                  strokeDasharray={v === 0 ? "4 4" : undefined} strokeWidth={1} />
            <text x={M.l - 6} y={sy(v) + 3.5} textAnchor="end" fontSize={10} fill="#94a3b8">{v > 0 ? `+${v}` : v}</text>
          </g>
        ))}
        {xTicks.map((a) => (
          <text key={a} x={sx(a)} y={H - M.b + 16} textAnchor="middle" fontSize={10} fill="#94a3b8">{a}</text>
        ))}
        <text x={(M.l + W - M.r) / 2} y={H - 2} textAnchor="middle" fontSize={10} fill="#64748b">age</text>

        {neighbours.map((s) => {
          const dim = highlightId !== null && highlightId !== s.id;
          const hot = highlightId === s.id;
          return segments(s.curve).map((seg, k) => (
            <path key={`${s.id}-${k}`} d={path(seg)} fill="none" stroke={color} strokeLinejoin="round" strokeLinecap="round"
                  strokeWidth={hot ? 3 : 1.75} opacity={dim ? 0.15 : hot ? 1 : 0.6}
                  onMouseEnter={() => onHighlight(s.id)} onMouseLeave={() => onHighlight(null)} />
          ));
        })}
        {segments(query.curve).map((seg, k) => (
          <path key={`q-${k}`} d={path(seg)} fill="none" stroke={QUERY_COLOR} strokeWidth={2.75}
                strokeLinejoin="round" strokeLinecap="round" />
        ))}
        {hoverAge !== null && (
          <g pointerEvents="none">
            <line x1={sx(hoverAge)} x2={sx(hoverAge)} y1={M.t} y2={H - M.b} stroke="#475569" strokeWidth={1} />
            {tooltipRows.map((r) => (
              <circle key={r.s.id} cx={sx(hoverAge)} cy={sy(r.v as number)} r={r.isQuery ? 4.5 : 3.5}
                      fill={r.isQuery ? QUERY_COLOR : color} stroke="#0f172a" strokeWidth={1.5} />
            ))}
          </g>
        )}
      </svg>

      {hoverAge !== null && tooltipRows.length > 0 && (
        <div
          className="pointer-events-none absolute top-6 z-20 min-w-[12rem] rounded-lg border border-slate-700 bg-slate-900/95 px-3 py-2 text-xs shadow-xl"
          style={tipLeft ? { right: `${(1 - sx(hoverAge) / W) * 100 + 2}%` } : { left: `${(sx(hoverAge) / W) * 100 + 2}%` }}
        >
          <p className="mb-1 font-semibold text-slate-200">Age {hoverAge}</p>
          {tooltipRows.map((r) => (
            <p key={r.s.id} className="flex items-center justify-between gap-3 text-slate-300">
              <span className="flex items-center gap-1.5 truncate">
                <span className="inline-block h-2 w-2 shrink-0 rounded-full" style={{ background: r.isQuery ? QUERY_COLOR : color }} />
                <span className={r.isQuery ? "font-semibold text-white" : ""}>{r.s.name}</span>
              </span>
              <span className="tabular-nums">{(r.v as number) > 0 ? "+" : ""}{(r.v as number).toFixed(1)}</span>
            </p>
          ))}
        </div>
      )}

      <div className="mt-1 flex flex-wrap gap-x-4 gap-y-1 text-[11px] text-slate-400">
        <span className="flex items-center gap-1.5"><span className="inline-block h-0.5 w-4 rounded" style={{ background: QUERY_COLOR }} />{query.name}</span>
        <span className="flex items-center gap-1.5"><span className="inline-block h-0.5 w-4 rounded" style={{ background: color }} />top-5 matches</span>
        <span className="flex items-center gap-1.5"><span className="inline-block w-4 border-t border-dashed border-slate-500" />BPM 0 = league average</span>
      </div>
    </figure>
  );
}
