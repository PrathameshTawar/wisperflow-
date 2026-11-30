# SAHAAY AI — Web client

React 19 + TypeScript + Vite single-page app for the Drishti (visual assistant) and Samvaad (gesture demo) flows.

```bash
npm ci
npm run dev        # http://localhost:5173  (proxies /api to http://127.0.0.1:8000)
npm run lint       # oxlint
npm run build      # tsc --strict + production bundle
```

Source layout:

- `src/App.tsx` — orchestration (camera loop, voice commands, OCR & speech integration)
- `src/components/` — `ConsentView`, `HomeView`, `DrishtiView`, `SamvaadView`, `ErrorView`, `SettingsSheet`
- `src/i18n.ts` — English, Hindi, and Marathi UI labels
- `src/types.ts` — API response types
- `src/constants.ts` — supported languages and spoken consent notices

The backend lives in [`../../backend`](../../backend); see the root README and `ARCHITECTURE.md`.
