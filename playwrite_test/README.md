# Playwright E2E Tests

End-to-end tests for the Deep Playground loss-landscape explorer, running
against a real browser.

## Setup (one time)

```bash
cd playwrite_test
npm install          # installs @playwright/test (pinned to 1.44 for Node 18)
npx playwright install chromium
```

## Run

```bash
cd ../playground  # or the repo root
npm run build     # the tests serve the built dist/ — always rebuild first
cd playwrite_test
npm test          # headless; use `npm run test:headed` to watch it run
```

The config starts its own static server (`python3 -m http.server 8123`
serving `../dist`) and tears it down when the run finishes.

## What is covered (`e2e.spec.js`)

1. Page load + full control surface present
2. Step button trains (epoch counter `000,001` style + loss readouts change)
3. Play/pause loop advances epochs
4. Optimizer switch rebuilds the network (epochs reset to 0)
5. Dataset thumbnail switches datasets
6. CSV upload (repo `test.csv`) + Clear CSV
7. CSV outlier detection reported in the status line (planted 100000)
8. Loss landscape: 40x40 grid computed, 2D canvas has rendered pixels,
   all stats present, 3D WebGL canvas active (three r128 uses a WebGL2
   context in Chromium)
9. Auto-tune: grid search completes with "Best:" and applies a valid
   config (lr/batch from the searched values)
10. Reset invalidates the computed landscape

Page errors / failed console errors fail the tests (WebGL/favicon
warnings are filtered).

## Notes

- Node 18 requires `@playwright/test` ≤ 1.44; newer versions demand
  Node 20+.
- Tests are `.js`, not `.ts` — files outside `src/` must stay out of
  tsify's typecheck (see `AGENTS.md`).
- The epoch counter is zero-padded with thousands separators
  (`000,001`), so tests compare numerically via `parseInt`.