# Strata Web UI — Frontend Style

## Approach

The Strata web interface is a **vanilla HTML/CSS/JS** application served alongside the Python HTTP server. There is no frontend framework (no React/Vue/Svelte), no build step, and no CSS preprocessor. The style system is a hand-written, layered CSS architecture composed of three files in `serve/web/`:

1. `tokens.css` — design tokens (colors, type scale, spacing, radius, motion, fonts).
2. `components.css` — shared atomic components (`st-*` class family).
3. `app.css` — page-level layout for the Chat, Images, Monitor, and About views.

This is documented explicitly at the top of `app.css`: "layout on top of tokens.css + components.css (the Strata UI kit). Colours, type, radii and shadows come only from the kit's tokens." The comment in `tokens.css` states the system is "Derived from the Gainsty design system" and the font license (`serve/web/fonts/OFL.txt`) identifies Outfit as the typeface under SIL Open Font License 1.1.

## Key Files

| File | Role |
|---|---|
| `serve/web/tokens.css` | Theme tokens: light/dark via `[data-theme="dark"]`, type scale, spacing, radius, color palette, shadows, `color-scheme`. |
| `serve/web/components.css` | Reusable component primitives: header, tabs, pill, card, metric, progress bar, gauge, table, badge, chat bubble, collapse, code block, composer, drawer, button, form controls, toast/alert. |
| `serve/web/app.css` | Page layouts (chat, monitor, about), responsive breakpoints, view-specific overrides, animations (cursor blink, toast-in). |
| `serve/web/index.html` | Shell that loads the three stylesheets, initializes theme before paint, and wires the four tabbed views plus the sprite SVG reference. |
| `serve/web/monitor.html` / `serve/web/monitor.js` | Standalone monitor dashboard using the same token/component layer. |
| `serve/web/app.js` | App logic (theme persistence, tab switching, chart rendering, localStorage-backed settings); no styling. |
| `serve/web/fonts/outfit-latin-wght.woff2` (+ext) | Variable font bundle for Outfit (weights 100–900). |
| `serve/web/sprite.svg` | Icon sprite referenced by `<svg class="st-icon"><use href="sprite.svg#i-…"/></svg>`. |

## Architecture and Conventions

### Layered CSS

The stylesheet stack is strict and ordered:

```
tokens.css → components.css → app.css
```

Components depend on tokens; pages depend on both. No file breaks this order.

### Token Naming

All design values live in CSS custom properties under the `--st-` namespace:

- Type: `--st-font`, `--st-font-mono`, `--st-fs-xs` … `--st-fs-display`, `--st-fw-*`, `--st-lh-*`.
- Spacing: `--st-s-1` (4px) through `--st-s-16` (64px) — a 4pt grid.
- Radius: `--st-r-sm` / `md` / `lg` / `xl` / `pill`.
- Motion: `--st-ease` (cubic-bezier), `--st-dur` (160ms).
- Colors: semantic names (`--st-accent`, `--st-info`, `--st-warn`, `--st-danger`, `--st-focus`, `--st-bg`, `--st-surface`, `--st-line`, `--st-ink*`).
- Shadows: `--st-sh-card`, `--st-sh-bar`, `--st-sh-pop`.

Dark mode is implemented purely by overriding the same tokens inside `[data-theme="dark"]`; there are no separate dark-mode classes. `index.html` sets `document.documentElement.dataset.theme` before first paint based on `localStorage("strata.theme")` or `prefers-color-scheme`, and `app.js` persists toggles to `localStorage`.

### Component Class Convention

Shared components use the BEM-like `st-` prefix: `st-header`, `st-tab`, `st-pill`, `st-card`, `st-metric`, `st-progress`, `st-gauge`, `st-table`, `st-badge`, `st-msg`, `st-bubble`, `st-collapse`, `st-code`, `st-composer`, `st-drawer`, `st-btn`, `st-field`, `st-input`, `st-slider`, `st-toggle`, `st-toast`, `st-toasts`. Pages compose these primitives with additional modifier classes (e.g. `st-btn--primary`, `st-badge--generating`, `st-toast--success`, `st-msg--user`, `st-msg--assistant`).

Icons are not inline SVGs but references into a single sprite via `<svg class="st-icon"> <use href="web/sprite.svg#i-…"/> </svg>`, with size modifiers `st-icon--sm` (16px) and `st-icon--lg` (24px).

### Layout Strategy

Layout uses CSS Flexbox and Grid exclusively — no floats, no positioning hacks beyond the drawer/scrim overlay. Two responsive breakpoints exist in `app.css`:

- `max-width: 1000px` — collapses the 4-column metrics grid to 2 columns, stacks the monitor row, and makes config forms single-column.
- `max-width: 640px` — shrinks padding, hides tab icons and the pill text, narrows chat/composer margins.

There is no mobile-first media query strategy; defaults target desktop and degrade downward.

### Typography and Color Semantics

- Default font: Outfit variable (SIL OFL 1.1, bundled as two woff2-variations subsets).
- Monospace fallback chain: `ui-monospace, SF Mono, Cascadia Code, Consolas, Liberation Mono`.
- Semantic colors map directly to state: accent = primary action, info = reading/queued, warn = warning, danger = error.
- Code blocks stay dark (`--st-code-bg`, `--st-code-ink`) regardless of theme.

### Accessibility

- Tab roles (`role="tablist"`, `role="tab"`, `aria-controls`, `aria-selected`) on the header navigation.
- `aria-live="polite"` on the status pill.
- `aria-checked` on toggles and segmented controls.
- `focus-visible` outline via `--st-focus`.
- Icons carry `aria-hidden="true"` when decorative.

### State Presentation

Component state is conveyed via attributes rather than extra classes:

- `data-state="generating" | "reading" | "queued" | "error"` on pills, tool-call blocks, badges.
- `data-tone="info" | "warn" | "danger"` on progress bars and sparklines.
- `aria-selected="true"` for active tabs.

### What Is Not Used

No Tailwind, no SCSS/Less, no PostCSS, no CSS-in-JS, no component library (Material/AntD/etc.), no responsive framework (Bootstrap/Bulma). The only external dependency is the bundled Outfit variable font.