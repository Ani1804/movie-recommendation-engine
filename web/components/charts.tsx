"use client";

import type { ReactNode } from "react";
import {
  Bar, BarChart, CartesianGrid, ErrorBar, LabelList, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis, Cell,
} from "recharts";

const tick = { fill: "var(--fg-muted)", fontSize: 12 };
const grid = <CartesianGrid stroke="var(--line)" strokeDasharray="2 4" vertical={false} />;
const tip = {
  contentStyle: { background: "var(--bg-raised)", border: "1px solid var(--line-strong)", borderRadius: 3, fontSize: 12.5, color: "var(--fg)" },
  labelStyle: { color: "var(--fg-muted)" },
  itemStyle: { color: "var(--fg)" },
  cursor: { stroke: "var(--line-strong)", fill: "var(--accent-soft)" },
};

export function ChartFrame({ title, caption, children, h = 320 }: { title: string; caption?: ReactNode; children: ReactNode; h?: number }) {
  return (
    <figure className="flex flex-col gap-3">
      {title && <figcaption className="display text-[22px] font-semibold leading-tight">{title}</figcaption>}
      <div style={{ height: h }} className="w-full">
        <ResponsiveContainer width="100%" height="100%">{children as React.ReactElement}</ResponsiveContainer>
      </div>
      {caption && <p className="max-w-[70ch] text-[13.5px] text-muted">{caption}</p>}
    </figure>
  );
}

export interface BarDatum { name: string; value: number; lo?: number; hi?: number; hero?: boolean }

export function ValueBars({ data, yLabel, digits = 3, h }: { data: BarDatum[]; yLabel: string; digits?: number; h?: number }) {
  const d = data.map((x) => ({ ...x, err: x.lo !== undefined && x.hi !== undefined ? [x.value - x.lo, x.hi - x.value] : undefined }));
  return (
    <ChartFrame title="" h={h}>
      <BarChart data={d} margin={{ top: 22, right: 8, left: 4, bottom: 4 }}>
        {grid}
        <XAxis dataKey="name" tick={tick} tickLine={false} axisLine={{ stroke: "var(--line-strong)" }} interval={0} />
        <YAxis tick={tick} tickLine={false} axisLine={false} width={44} label={{ value: yLabel, angle: -90, position: "insideLeft", fill: "var(--fg-muted)", fontSize: 12, dx: -2 }} />
        <Tooltip {...tip} formatter={(v) => [Number(v).toFixed(digits), yLabel]} />
        <Bar dataKey="value" radius={[3, 3, 0, 0]} maxBarSize={64}>
          {d.map((x) => <Cell key={x.name} fill={x.hero ? "var(--accent)" : "var(--chart-2)"} />)}
          <ErrorBar dataKey="err" stroke="var(--fg-muted)" strokeWidth={1.5} width={6} />
          <LabelList dataKey="value" position="top" formatter={(v: unknown) => Number(v).toFixed(digits)} style={{ fill: "var(--fg)", fontSize: 12, fontVariantNumeric: "tabular-nums" }} offset={10} />
        </Bar>
      </BarChart>
    </ChartFrame>
  );
}

export interface Series { key: string; label: string; color: string; dash?: string }

export function MultiLine({ data, series, x, xLabel, yLabel, xScale = "linear", xTicks, digits = 3, h = 340 }: {
  data: Record<string, number>[]; series: Series[]; x: string; xLabel: string; yLabel: string;
  xScale?: "linear" | "log"; xTicks?: number[]; digits?: number; h?: number;
}) {
  return (
    <ChartFrame title="" h={h}>
      <LineChart data={data} margin={{ top: 12, right: 112, left: 4, bottom: 18 }}>
        {grid}
        <XAxis dataKey={x} type="number" scale={xScale} domain={["dataMin", "dataMax"]} ticks={xTicks} tick={tick} tickLine={false}
          axisLine={{ stroke: "var(--line-strong)" }} label={{ value: xLabel, position: "insideBottom", offset: -12, fill: "var(--fg-muted)", fontSize: 12 }} />
        <YAxis tick={tick} tickLine={false} axisLine={false} width={48} label={{ value: yLabel, angle: -90, position: "insideLeft", fill: "var(--fg-muted)", fontSize: 12, dx: -4 }} />
        <Tooltip {...tip} formatter={(v, n) => [Number(v).toFixed(digits), String(n)]} labelFormatter={(l) => `${xLabel}: ${l}`} />
        {series.map((s) => (
          <Line key={s.key} dataKey={s.key} name={s.label} stroke={s.color} strokeWidth={s.dash ? 1.75 : 2.25} strokeDasharray={s.dash}
            dot={{ r: 3, strokeWidth: 0, fill: s.color }} activeDot={{ r: 5, stroke: "var(--bg)", strokeWidth: 2 }} isAnimationActive={false}>
            <LabelList dataKey={s.key} content={(p) => {
              const { index, x: px, y: py } = p as { index?: number; x?: number; y?: number };
              return index === data.length - 1 ? <text x={Number(px) + 10} y={Number(py) + 4} fill="var(--fg)" fontSize={12}>{s.label}</text> : null;
            }} />
          </Line>
        ))}
      </LineChart>
    </ChartFrame>
  );
}

export function HBars({ data, xLabel, digits = 3, h = 360, signed }: { data: { name: string; value: number }[]; xLabel: string; digits?: number; h?: number; signed?: boolean }) {
  return (
    <ChartFrame title="" h={h}>
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 52, left: 8, bottom: 22 }}>
        <CartesianGrid stroke="var(--line)" strokeDasharray="2 4" horizontal={false} />
        <XAxis type="number" tick={tick} tickLine={false} axisLine={{ stroke: "var(--line-strong)" }} label={{ value: xLabel, position: "insideBottom", offset: -12, fill: "var(--fg-muted)", fontSize: 12 }} />
        <YAxis type="category" dataKey="name" tick={tick} tickLine={false} axisLine={false} width={150} />
        <Tooltip {...tip} formatter={(v) => [(signed && Number(v) > 0 ? "+" : "") + Number(v).toFixed(digits), xLabel]} />
        <Bar dataKey="value" fill="var(--accent)" radius={[0, 3, 3, 0]} maxBarSize={22}>
          <LabelList dataKey="value" position="right" formatter={(v: unknown) => (signed && Number(v) > 0 ? "+" : "") + Number(v).toFixed(digits)} style={{ fill: "var(--fg)", fontSize: 12, fontVariantNumeric: "tabular-nums" }} />
        </Bar>
      </BarChart>
    </ChartFrame>
  );
}

export function GroupedBars({ data, keys, yLabel, digits = 3, h = 320 }: { data: Record<string, number | string>[]; keys: Series[]; yLabel: string; digits?: number; h?: number }) {
  return (
    <ChartFrame title="" h={h}>
      <BarChart data={data} margin={{ top: 22, right: 8, left: 4, bottom: 4 }}>
        {grid}
        <XAxis dataKey="name" tick={tick} tickLine={false} axisLine={{ stroke: "var(--line-strong)" }} interval={0} />
        <YAxis tick={tick} tickLine={false} axisLine={false} width={44} label={{ value: yLabel, angle: -90, position: "insideLeft", fill: "var(--fg-muted)", fontSize: 12, dx: -2 }} />
        <Tooltip {...tip} formatter={(v, n) => [Number(v).toFixed(digits), String(n)]} />
        {keys.map((k) => (
          <Bar key={k.key} dataKey={k.key} name={k.label} fill={k.color} radius={[2, 2, 0, 0]} maxBarSize={28}>
            <LabelList dataKey={k.key} position="top" formatter={(v: unknown) => Number(v).toFixed(digits)} style={{ fill: "var(--fg-muted)", fontSize: 11, fontVariantNumeric: "tabular-nums" }} />
          </Bar>
        ))}
      </BarChart>
    </ChartFrame>
  );
}

export function Legend({ items }: { items: { label: string; color: string }[] }) {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-[13px] text-muted">
      {items.map((i) => (
        <li key={i.label} className="flex items-center gap-2">
          <span aria-hidden className="inline-block h-[3px] w-4 rounded-full" style={{ background: i.color }} />
          {i.label}
        </li>
      ))}
    </ul>
  );
}
