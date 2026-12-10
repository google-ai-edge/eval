/**
 * @license
 * Copyright 2026 The AI Edge Model Explorer Authors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 * ==============================================================================
 */

/**
 * Lazily loads the self-contained single-file `<model-explorer-visualizer>`
 * Custom Element bundle (`main_browser.js`) once per document and resolves
 * when the Custom Element is defined.
 */

export const MODEL_EXPLORER_BUNDLE_URL = 'vendor/model-explorer/main_browser.js';

let loadPromise: Promise<void> | null = null;

/** Ensures `<model-explorer-visualizer>` is registered in `customElements`. */
export function ensureModelExplorerDefined(
  bundleUrl: string = MODEL_EXPLORER_BUNDLE_URL,
): Promise<void> {
  if (typeof customElements === 'undefined') {
    return Promise.reject(new Error('Custom Elements are not supported in this environment.'));
  }
  if (customElements.get('model-explorer-visualizer')) {
    return Promise.resolve();
  }
  if (!loadPromise) {
    loadPromise = new Promise<void>((resolve, reject) => {
      const existing = document.querySelector<HTMLScriptElement>(
        `script[data-model-explorer-bundle="true"]`,
      );
      if (existing) {
        customElements.whenDefined('model-explorer-visualizer').then(() => resolve(), reject);
        return;
      }
      const script = document.createElement('script');
      script.src = bundleUrl;
      script.async = true;
      script.dataset['modelExplorerBundle'] = 'true';
      script.addEventListener(
        'load',
        () => {
          customElements.whenDefined('model-explorer-visualizer').then(() => resolve(), reject);
        },
        {once: true},
      );
      script.addEventListener(
        'error',
        () => {
          loadPromise = null;
          reject(new Error(`Failed to load Model Explorer bundle from ${bundleUrl}`));
        },
        {once: true},
      );
      document.head.append(script);
    });
  }
  return loadPromise;
}

/** Resets cached loader state (for unit tests). */
export function resetModelExplorerLoaderForTest(): void {
  loadPromise = null;
}
