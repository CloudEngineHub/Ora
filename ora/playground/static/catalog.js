// Robot / scene catalogs and fuzzy search. A remote station advertises its own (station_hello catalog,
// variants, arms).
const LABELS = new Map();  // task id -> the display name its station's catalog gives it (the id and the prompt are the task's own)
export function learn(catalog) { for (const { tasks } of catalog || []) for (const t of tasks) if (t.label) LABELS.set(t.name, t.label); }
export const pretty = n => (LABELS.get(n) ?? n).replace(/^(reasoning_pnp_|eval_)/, '').replace(/_/g, ' ');

// Subsequence match with bonuses for word starts and contiguous runs; 0 = no match.
function score(q, text) {
  const t = text.toLowerCase();
  if (t.includes(q)) return 1000 - t.indexOf(q) + (/[\s_]/.test(t[t.indexOf(q) - 1] ?? ' ') ? 200 : 0);
  let s = 0, run = 0, j = 0;
  for (let i = 0; i < t.length && j < q.length; i++) {
    if (t[i] !== q[j]) { run = 0; continue; }
    run++; s += 1 + run * 2 + (i === 0 || /[\s_]/.test(t[i - 1]) ? 6 : 0); j++;
  }
  return j === q.length ? s : 0;
}
// Fuzzy search over name (weighted) and description; every whitespace-separated term must match.
export function searchTasks(catalog, query, limit = 40) {
  const terms = query.trim().toLowerCase().split(/\s+/).filter(Boolean), out = [];
  for (const { suite, tasks } of catalog) for (const t of tasks) {
    let total = 0;
    for (const q of terms) { const s = Math.max(score(q, pretty(t.name)) * 2, score(q, t.name) * 2, score(q, t.prompt || '')); if (!s) { total = 0; break; } total += s; }  // display name, id, prompt
    if (!terms.length || total) out.push({ ...t, suite, score: total });
  }
  return out.sort((a, b) => b.score - a.score || !!a.postponed - !!b.postponed).slice(0, limit);  // no query: each suite's order, postponed tasks last
}
export function searchItems(items, query) {
  const q = query.trim().toLowerCase(); if (!q) return items;
  return items.filter(x => score(q, `${x.label} ${x.detail ?? ''}`));
}
