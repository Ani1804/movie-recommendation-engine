"use client";

import { useEffect, useState } from "react";

type Mode = "system" | "dark" | "light";

export function ThemeToggle() {
  const [mode, setMode] = useState<Mode>("system");
  useEffect(() => {
    try {
      const t = localStorage.getItem("theme");
      // eslint-disable-next-line react-hooks/set-state-in-effect -- read the stored theme after mount
      if (t === "dark" || t === "light") setMode(t);
    } catch {
      /* ignore */
    }
  }, []);
  const next = () => {
    const m: Mode = mode === "system" ? "light" : mode === "light" ? "dark" : "system";
    setMode(m);
    try {
      if (m === "system") localStorage.removeItem("theme");
      else localStorage.setItem("theme", m);
    } catch {
      /* ignore */
    }
    if (m === "system") delete document.documentElement.dataset.theme;
    else document.documentElement.dataset.theme = m;
  };
  return (
    <button
      type="button"
      onClick={next}
      aria-label={`Theme: ${mode}. Switch theme`}
      className="ml-1 rounded-sm border border-line px-2.5 py-1.5 text-[13px] text-muted hover:text-fg"
    >
      {mode === "system" ? "Auto" : mode === "dark" ? "Dark" : "Light"}
    </button>
  );
}
