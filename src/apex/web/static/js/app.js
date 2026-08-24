/* Apex — the live layer.
 *
 * Every page works with this file missing. That is not a style preference: the
 * dashboard is opened during an incident, sometimes on a phone on a bad
 * connection, and a page that needs a script before it can tell you whether an
 * engine is halted is a page that fails when it matters. So the server renders
 * the truth, and this improves on it — refreshing it in place, making tables
 * sortable, drawing the equity curve, keeping "4 seconds ago" honest.
 *
 * No framework, no build step, no external origin. The whole file is vendored,
 * runs from one <script defer>, and touches nothing it did not find in the DOM.
 *
 * The one rule worth stating: **this never sends anything.** Every request here
 * is a GET against a read-only endpoint. Acting on the world is what the forms
 * are for, because a form is a thing an operator can see themselves press.
 */

(() => {
  "use strict";

  const REFRESH_MS = 5000;
  const MAX_BACKOFF_MS = 60000;

  /* ── Small helpers ───────────────────────────────────────────────────── */

  const $ = (selector, root = document) => root.querySelector(selector);
  const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

  /** Escape text destined for innerHTML. Symbols and reasons come from a
   *  broker and a database, and neither is a trusted author. */
  const esc = (value) =>
    String(value ?? "").replace(
      /[&<>"']/g,
      (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c],
    );

  const num = (value) => {
    const parsed = Number.parseFloat(value);
    return Number.isFinite(parsed) ? parsed : null;
  };

  /* ── Theme ───────────────────────────────────────────────────────────── */

  const THEME_KEY = "apex.theme";

  function applyTheme(theme) {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem(THEME_KEY, theme);
    } catch {
      /* Private browsing. The theme simply will not persist. */
    }
    const toggle = $("[data-theme-toggle]");
    if (toggle) {
      toggle.textContent = theme === "dark" ? "Light" : "Dark";
      toggle.setAttribute(
        "aria-label",
        theme === "dark" ? "Switch to the light theme" : "Switch to the dark theme",
      );
    }
  }

  function initTheme() {
    let stored = null;
    try {
      stored = localStorage.getItem(THEME_KEY);
    } catch {
      /* ignored */
    }
    applyTheme(stored || document.documentElement.dataset.theme || "dark");

    const toggle = $("[data-theme-toggle]");
    if (!toggle) return;
    toggle.addEventListener("click", () => {
      applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark");
    });
  }

  /* ── Relative time ───────────────────────────────────────────────────── */

  const UNITS = [
    [86400, "d"],
    [3600, "h"],
    [60, "m"],
    [1, "s"],
  ];

  /** "4s ago", "12m ago". Short because it sits in a table cell, and relative
   *  because during an incident the useful question is "how long since", not
   *  "at what time". The absolute time stays in the title attribute. */
  function ago(iso) {
    const then = Date.parse(iso);
    if (Number.isNaN(then)) return "";
    let seconds = Math.max(0, Math.round((Date.now() - then) / 1000));
    if (seconds < 5) return "just now";
    for (const [size, suffix] of UNITS) {
      if (seconds >= size) return `${Math.floor(seconds / size)}${suffix} ago`;
    }
    return "just now";
  }

  function refreshTimes(root = document) {
    for (const element of $$("[data-ago]", root)) {
      const iso = element.dataset.ago;
      if (!iso) continue;
      element.textContent = ago(iso);
      if (!element.title) element.title = new Date(iso).toLocaleString();
    }
  }

  /* ── Sortable tables ─────────────────────────────────────────────────── */

  /** Sorts what is already on the page. Deliberately not a server round trip:
   *  the table is at most a few hundred rows, and a sort that needs the network
   *  is a sort that fails when the network does. */
  function initSorting() {
    for (const table of $$("table[data-sortable]")) {
      const headers = $$("thead th", table);
      headers.forEach((header, index) => {
        if (header.dataset.sort === "off") return;
        header.dataset.sort = header.dataset.sort || "auto";
        header.tabIndex = 0;
        const activate = () => sortBy(table, index, header);
        header.addEventListener("click", activate);
        header.addEventListener("keydown", (event) => {
          if (event.key === "Enter" || event.key === " ") {
            event.preventDefault();
            activate();
          }
        });
      });
    }
  }

  function cellValue(row, index) {
    const cell = row.cells[index];
    if (!cell) return "";
    // An explicit sort key wins: a formatted date and a formatted price both
    // sort wrongly as text, and the server already knows the real value.
    if (cell.dataset.value !== undefined) return cell.dataset.value;
    const time = $("[data-ago]", cell);
    if (time) return time.dataset.ago;
    return cell.textContent.trim();
  }

  function sortBy(table, index, header) {
    const body = $("tbody", table);
    if (!body) return;
    const ascending = header.getAttribute("aria-sort") !== "ascending";

    for (const other of $$("thead th", table)) other.removeAttribute("aria-sort");
    header.setAttribute("aria-sort", ascending ? "ascending" : "descending");

    const rows = $$("tr", body).filter((row) => !row.classList.contains("detail"));
    rows.sort((left, right) => {
      const a = cellValue(left, index);
      const b = cellValue(right, index);
      const na = num(a);
      const nb = num(b);
      const result = na !== null && nb !== null ? na - nb : String(a).localeCompare(String(b));
      return ascending ? result : -result;
    });
    for (const row of rows) body.appendChild(row);
  }

  /* ── Filtering ───────────────────────────────────────────────────────── */

  function initFilters() {
    for (const input of $$("[data-filter]")) {
      const table = $(input.dataset.filter);
      if (!table) continue;
      const apply = () => {
        const needle = input.value.trim().toLowerCase();
        let shown = 0;
        for (const row of $$("tbody tr", table)) {
          const match = !needle || row.textContent.toLowerCase().includes(needle);
          row.hidden = !match;
          if (match) shown += 1;
        }
        const count = $(`[data-filter-count="${input.dataset.filter}"]`);
        if (count) count.textContent = String(shown);
      };
      input.addEventListener("input", apply);
      apply();
    }
  }

  /* ── Confirmation ────────────────────────────────────────────────────── */

  /** Keeps a destructive button disabled until the word is typed exactly.
   *
   *  The server checks this too, and the server's check is the one that counts.
   *  This exists so the button *looks* the way it behaves — a control that is
   *  clickable but always refuses teaches an operator to click and see. */
  function initConfirmations() {
    for (const form of $$("form[data-confirm-word]")) {
      const word = form.dataset.confirmWord.toUpperCase();
      const input = $("[data-confirm-input]", form);
      const button = $("button[type=submit]", form);
      if (!input || !button) continue;
      const check = () => {
        button.disabled = input.value.trim().toUpperCase() !== word;
      };
      input.addEventListener("input", check);
      check();
    }
  }

  /* ── Toasts ──────────────────────────────────────────────────────────── */

  function toast(message) {
    let host = $(".toasts");
    if (!host) {
      host = document.createElement("div");
      host.className = "toasts";
      host.setAttribute("role", "status");
      host.setAttribute("aria-live", "polite");
      document.body.appendChild(host);
    }
    const item = document.createElement("div");
    item.className = "toast";
    item.textContent = message;
    host.appendChild(item);
    setTimeout(() => item.remove(), 6000);
  }

  /* ── Live refresh ────────────────────────────────────────────────────── */

  /** Polls one endpoint and repaints the pieces of the page it owns.
   *
   *  Polling rather than a socket, deliberately: the trader writes on a
   *  fifteen-second cycle, so a five-second poll is never more than a cycle
   *  behind, and a poll survives a proxy that a long-lived connection does not.
   *
   *  Failures back off and the indicator says so. A dashboard that silently
   *  stops updating is worse than one that never updated, because it looks
   *  exactly like a market that has gone quiet. */
  function initLive() {
    const root = $("[data-live]");
    if (!root) return;
    const url = root.dataset.live;
    const indicator = $("[data-live-indicator]");
    let delay = REFRESH_MS;
    let previous = null;

    const setState = (state, text) => {
      if (!indicator) return;
      indicator.dataset.state = state;
      indicator.textContent = text;
    };

    async function tick() {
      try {
        const response = await fetch(url, {
          headers: { Accept: "application/json" },
          credentials: "same-origin",
        });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = await response.json();
        paint(data, previous);
        previous = data;
        delay = REFRESH_MS;
        setState("live", "live");
      } catch (error) {
        // Doubling, capped. A dashboard hammering a database that is already
        // struggling is a dashboard making the incident worse.
        delay = Math.min(delay * 2, MAX_BACKOFF_MS);
        setState("error", `reconnecting in ${Math.round(delay / 1000)}s`);
      } finally {
        setTimeout(tick, delay);
      }
    }

    // Pause while the tab is hidden. Nobody is reading it, and a laptop lid
    // closed overnight should not have made a thousand requests.
    document.addEventListener("visibilitychange", () => {
      if (!document.hidden) {
        delay = REFRESH_MS;
        tick();
      }
    });

    tick();
  }

  function paint(data, previous) {
    paintEngines(data.engines || []);
    paintPositions(data.positions || []);
    paintAlerts(data.alerts || [], (previous && previous.alerts) || []);
    refreshTimes();
  }

  function paintEngines(engines) {
    const body = $("[data-engines]");
    if (!body) return;
    body.innerHTML = engines
      .map((engine) => {
        const status = esc(engine.status);
        const stale = engine.stale
          ? '<span class="pill stale">stale</span>'
          : "";
        const cycle = engine.last_cycle_at
          ? `<span data-ago="${esc(engine.last_cycle_at)}"></span> ${stale}`
          : '<span class="muted">never</span>';
        const halted = engine.halted_reason
          ? `<tr class="detail"><td colspan="5">Halted: ${esc(engine.halted_reason)}</td></tr>`
          : "";
        return `<tr>
          <td>${esc(engine.engine)}</td>
          <td><span class="pill ${status}">${status}</span></td>
          <td>${cycle}</td>
          <td class="num">${esc(engine.peak_equity || "—")} ${esc(engine.currency)}</td>
          <td class="num">${esc(engine.day_realised_pnl)} <span class="muted">/ ${esc(
            engine.day_trade_count,
          )}</span></td>
        </tr>${halted}`;
      })
      .join("");
  }

  function paintPositions(positions) {
    const body = $("[data-positions]");
    if (!body) return;
    const count = $("[data-position-count]");
    if (count) count.textContent = String(positions.length);

    if (!positions.length) {
      body.innerHTML = '<tr><td colspan="6" class="empty">Flat.</td></tr>';
      return;
    }
    body.innerHTML = positions
      .map((position) => {
        const side = esc(position.direction);
        return `<tr>
          <td>${esc(position.symbol)}</td>
          <td class="${side}">${side}</td>
          <td class="num" data-value="${esc(position.quantity)}">${esc(position.quantity)}</td>
          <td class="num" data-value="${esc(position.entry_price)}">${esc(
            position.entry_price,
          )}</td>
          <td class="num">${esc(position.stop_loss || "none")}</td>
          <td><span data-ago="${esc(position.opened_at)}"></span></td>
        </tr>`;
      })
      .join("");
  }

  function paintAlerts(alerts, previous) {
    const host = $("[data-alerts]");
    if (!host) return;
    const card = host.closest(".card");
    if (card) card.hidden = alerts.length === 0;

    host.innerHTML = alerts
      .map(
        (alert) => `<li>
          <strong>${esc(alert.title)}</strong> — ${esc(alert.body)}
          <span class="muted" data-ago="${esc(alert.occurred_at)}"></span>
        </li>`,
      )
      .join("");

    // Announce only what is new. An alert that has been on screen for an hour
    // does not need announcing again every five seconds.
    const seen = new Set(previous.map((alert) => alert.title + alert.occurred_at));
    for (const alert of alerts) {
      if (!seen.has(alert.title + alert.occurred_at)) toast(alert.title);
    }
  }

  /* ── Equity chart ────────────────────────────────────────────────────── */

  /** Draws the curve as inline SVG from the numbers the page was given.
   *
   *  No charting library: one line over a few thousand points is a path
   *  element, and a dependency that renders it is a dependency to keep current
   *  for a decade. The table beside it stays authoritative — the drawing is a
   *  shape, and the figures are the figures. */
  function initChart() {
    const host = $("[data-chart]");
    if (!host) return;

    const draw = async () => {
      let points = [];
      try {
        const response = await fetch(host.dataset.chart, { credentials: "same-origin" });
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        points = (await response.json()).points || [];
      } catch {
        host.innerHTML = '<p class="empty">The equity curve could not be loaded.</p>';
        return;
      }
      if (points.length < 2) {
        host.innerHTML = '<p class="empty">Not enough snapshots to draw a curve yet.</p>';
        return;
      }

      const values = points.map((point) => num(point.equity)).filter((v) => v !== null);
      const times = points.map((point) => Date.parse(point.at));
      const lowest = Math.min(...values);
      const highest = Math.max(...values);
      // A flat curve would otherwise divide by zero and draw nothing at all.
      const span = highest - lowest || Math.abs(highest) || 1;
      const pad = span * 0.08;
      const top = highest + pad;
      const bottom = lowest - pad;
      const width = 1000;
      const height = 260;

      const x = (index) =>
        times.length < 2
          ? 0
          : ((times[index] - times[0]) / (times[times.length - 1] - times[0] || 1)) * width;
      const y = (value) => height - ((value - bottom) / (top - bottom || 1)) * height;

      const line = values.map((value, index) => `${x(index).toFixed(1)},${y(value).toFixed(1)}`);
      const area = `0,${height} ${line.join(" ")} ${width},${height}`;

      host.innerHTML = `
        <svg class="chart" viewBox="0 0 ${width} ${height}" preserveAspectRatio="none"
             role="img" aria-label="Equity from ${lowest} to ${highest}">
          <polygon class="fill" points="${area}"></polygon>
          <polyline class="line" points="${line.join(" ")}"></polyline>
        </svg>
        <div class="field-row" style="justify-content:space-between">
          <span class="note mono">low ${lowest}</span>
          <span class="note mono">high ${highest}</span>
        </div>`;
    };

    draw();
  }

  /* ── Keyboard ────────────────────────────────────────────────────────── */

  /** Vim-ish jumps: g then o, p, t, s, c. Somebody watching this all day
   *  should not have to reach for a mouse to change page. */
  function initKeyboard() {
    const routes = {
      o: "/",
      p: "/positions",
      t: "/trades",
      s: "/signals",
      c: "/control",
    };
    let armed = false;
    document.addEventListener("keydown", (event) => {
      const tag = (event.target.tagName || "").toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select") return;
      if (event.metaKey || event.ctrlKey || event.altKey) return;

      if (event.key === "g") {
        armed = true;
        setTimeout(() => {
          armed = false;
        }, 1200);
        return;
      }
      if (armed && routes[event.key]) {
        window.location.href = routes[event.key];
      }
      armed = false;
    });
  }

  /* ── Start ───────────────────────────────────────────────────────────── */

  function start() {
    initTheme();
    refreshTimes();
    setInterval(refreshTimes, 1000);
    initSorting();
    initFilters();
    initConfirmations();
    initLive();
    initChart();
    initKeyboard();
    document.documentElement.classList.add("js");
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", start);
  } else {
    start();
  }
})();
