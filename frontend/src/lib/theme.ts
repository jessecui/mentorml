import { useCallback, useEffect, useState } from "react";

// Light or dark. With no saved choice the app follows the system setting (and
// keeps following it if that changes); the header toggle saves an explicit
// choice. index.html applies the same rule before first paint. The choice is
// also kept in a cookie on .jessecui.com, so the other apps and the main site
// open in the same theme.
export const THEME_STORAGE_KEY = "mentorml:theme";

export type Theme = "light" | "dark";

const systemQuery = () => window.matchMedia("(prefers-color-scheme: dark)");

function sharedTheme(): Theme | null {
  const match = document.cookie.match(/(?:^|; )theme=(light|dark)/);
  return match ? (match[1] as Theme) : null;
}

function saveSharedTheme(theme: Theme) {
  const domain = location.hostname.endsWith("jessecui.com") ? "; Domain=.jessecui.com" : "";
  document.cookie = `theme=${theme}; Path=/; Max-Age=31536000; SameSite=Lax${domain}`;
}

function savedTheme(): Theme | null {
  const shared = sharedTheme();
  if (shared) return shared;
  try {
    const value = localStorage.getItem(THEME_STORAGE_KEY);
    return value === "light" || value === "dark" ? value : null;
  } catch {
    return null; // storage unavailable (private mode)
  }
}

function applyTheme(theme: Theme) {
  document.documentElement.classList.toggle("dark", theme === "dark");
}

export function useTheme() {
  const [theme, setTheme] = useState<Theme>(() =>
    document.documentElement.classList.contains("dark") ? "dark" : "light",
  );

  // Follow system changes until the user picks a theme themselves
  useEffect(() => {
    const query = systemQuery();
    const onChange = () => {
      if (savedTheme()) return;
      const next: Theme = query.matches ? "dark" : "light";
      applyTheme(next);
      setTheme(next);
    };
    query.addEventListener("change", onChange);
    return () => query.removeEventListener("change", onChange);
  }, []);

  const toggleTheme = useCallback(() => {
    setTheme((current) => {
      const next: Theme = current === "dark" ? "light" : "dark";
      applyTheme(next);
      // The choice is always saved as given, so every app and the main site
      // read the same value
      saveSharedTheme(next);
      try {
        localStorage.setItem(THEME_STORAGE_KEY, next);
      } catch {
        // Not saved here; the shared cookie still carries the choice
      }
      return next;
    });
  }, []);

  return { theme, toggleTheme };
}
