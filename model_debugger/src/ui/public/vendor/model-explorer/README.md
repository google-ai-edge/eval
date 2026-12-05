# Model Explorer Visualizer Bundle

Self-contained single-file `<model-explorer-visualizer>` Custom Element bundle
(`model-explorer/main_browser.js`):

- Source: `https://github.com/google-ai-edge/model-explorer` (built via
  `scripts/build_npm.sh`, `src/ui/custom_element_npm/dist/main_browser.js`,
  which inlines the worker, CSS, Material Icons font, and font atlases for
  zero-fetch Shadow DOM hosting).
- License: `../licenses/model-explorer.txt` (Apache-2.0).
- Loaded lazily by `src/analyses/intermediate_tensors/model_explorer_loader.ts`
  for `MappingGraphView`.
- SHA256 of `main_browser.js`:
  `6a0705d819e5349a882132b8126a962477e9ffacaabd6658e24a0ebb2158d024`.
