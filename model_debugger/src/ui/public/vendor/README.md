# Model Explorer Visualizer Assets

Model Explorer visualizer assets (`model-explorer/`):

- Single-file embeddable bundle (`main_browser.js`):
  - Source: `https://github.com/google-ai-edge/model-explorer` (built via
    `scripts/build_npm.sh`, `src/ui/custom_element_npm/dist/main_browser.js`).
  - SHA256 of `main_browser.js`:
    `6a0705d819e5349a882132b8126a962477e9ffacaabd6658e24a0ebb2158d024`.
- Legacy 0.1.2 worker and static files (`worker.js`, `static_files/`):
  - Source: npm package `ai-edge-model-explorer-visualizer@0.1.2`
    (sha1 `03787282b2751df9f751ec78e9751ee8729e28ad`), `package/dist/worker.js`
    and `package/dist/static_files/`, copied unchanged.
  - SHA256 of `worker.js`:
    `f857968b63b0a40fb48ed2d63d50e86a73be943c558f4098fd44855735efd738`.
- License: `../licenses/model-explorer.txt` (Apache-2.0).
