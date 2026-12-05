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

import {TestBed} from '@angular/core/testing';
import {afterEach, beforeAll, describe, expect, it, vi} from 'vitest';
import type {ExecutionGraphNode} from '../../server/contracts/artifacts';
import type {GraphArchModel} from './graph_arch_data';
import type {GraphMappingView, GraphPairSave} from './intermediate_graph_arch';
import {MappingGraphView} from './mapping_graph_view';
import type {MappingContext, MappingRegionGraph} from './mapping_model';
import {resetModelExplorerLoaderForTest} from './model_explorer_loader';
import type {
  ModelExplorerTensorDecoration,
  ModelExplorerTensorRef,
  ModelExplorerVisualizerElement,
} from './model_explorer_types';

class FakeModelExplorerVisualizer extends HTMLElement {
  graphCollections: unknown;
  config: unknown;
  initialUiState: unknown;
  theme: 'light' | 'dark' = 'light';
  refreshTheme = vi.fn();
  fitPaneGraph = vi.fn(() => true);
  setPaneBackground = vi.fn(() => true);
  setTensorDecorations = vi.fn(
    (_decorations: ModelExplorerTensorDecoration[], _paneIndex?: number) => {},
  );
  setSelectedTensor = vi.fn((_tensor: ModelExplorerTensorRef | null, _paneIndex?: number) => true);
}

function makeRegion(id: string, runtime: string): MappingRegionGraph {
  const nodes: ExecutionGraphNode[] = [
    {
      id: 'boundary:inputs',
      label: 'Inputs',
      namespace: '',
      incomingEdges: [],
      outputsMetadata: [{id: '0', attrs: [{key: 'tensor_shape', value: 'float32[1,4,8]'}]}],
    },
    {
      id: 'norm',
      label: 'RMSNorm',
      namespace: 'layer_3/attn',
      incomingEdges: [
        {sourceNodeId: 'boundary:inputs', sourceNodeOutputId: '0', targetNodeInputId: '0'},
      ],
      outputsMetadata: [
        {
          id: '0',
          attrs: [
            {key: 'tensor_shape', value: 'float32[1,4,8]'},
            {key: 'point_id', value: 'p-norm'},
          ],
        },
      ],
    },
    {
      id: 'attn',
      label: 'Attention',
      namespace: 'layer_3/attn',
      incomingEdges: [{sourceNodeId: 'norm', sourceNodeOutputId: '0', targetNodeInputId: '0'}],
      outputsMetadata: [{id: '0', attrs: [{key: 'tensor_shape', value: 'float32[1,4,8]'}]}],
    },
  ];
  return {
    id,
    signature: 'decode',
    runtime,
    nodes,
    mappingPresentation: {
      anchors: {
        output: {outputNode: 'attn', outputPort: '0', expandedGroups: ['layer_3/attn']},
      },
    },
  };
}

const baseContext: MappingContext = {
  layer: 3,
  block: 'Attention',
  anchor: 'output',
  label: 'Attention output',
  title: 'Layer 3 · Attention',
  stage: 'decode',
};

describe('MappingGraphView', () => {
  beforeAll(() => {
    if (!customElements.get('model-explorer-visualizer')) {
      customElements.define('model-explorer-visualizer', FakeModelExplorerVisualizer);
    }
  });

  afterEach(() => {
    resetModelExplorerLoaderForTest();
    delete document.documentElement.dataset['theme'];
    vi.restoreAllMocks();
  });

  it('mounts one 2-pane model-explorer-visualizer, applies decorations, and handles tensor pairing events', async () => {
    TestBed.configureTestingModule({});
    const fixture = TestBed.createComponent(MappingGraphView);
    const refRegion = makeRegion('ref-g', 'LiteRT-LM');
    const targetRegion = makeRegion('target-g', 'PyTorch');

    const savedPairs: GraphPairSave[] = [];
    const deletedPairs: string[][] = [];
    const mappingViews: GraphMappingView[] = [];
    let closed = 0;

    fixture.componentInstance.pairSave.subscribe((p) => savedPairs.push(p));
    fixture.componentInstance.pairDelete.subscribe((ids) => deletedPairs.push(ids));
    fixture.componentInstance.mappingChange.subscribe((v) => mappingViews.push(v));
    fixture.componentInstance.closeMapping.subscribe(() => closed++);

    fixture.componentRef.setInput('context', baseContext);
    fixture.componentRef.setInput('refRegion', refRegion);
    fixture.componentRef.setInput('targetRegion', targetRegion);
    fixture.componentRef.setInput('model', {
      manualPairs: [
        {
          id: 'manual-1',
          label: 'norm <-> norm',
          ref: {signature: 'decode', node: 'norm', output: '0', point: 'decode:norm:0'},
          target: {signature: 'decode', node: 'norm', output: '0', point: 'decode:norm:0'},
          tag: {
            value: 0.99,
            text: '0.990',
            bg: '#e8f0fe',
            fg: '#1a73e8',
            title: 'Cosine 0.990',
            observed: true,
            shape: '1,4,8',
            source: 'norm',
          },
        },
      ],
      points: {ref: {}, target: {}},
      pointPairs: {},
      provenance: 'LiteRT-LM vs PyTorch',
    } as unknown as GraphArchModel);

    fixture.detectChanges();
    await Promise.resolve();
    fixture.detectChanges();

    const el = fixture.nativeElement.querySelector(
      'model-explorer-visualizer',
    ) as unknown as FakeModelExplorerVisualizer & ModelExplorerVisualizerElement;
    expect(el).not.toBeNull();
    expect((el.graphCollections as unknown[]).length).toBe(2);

    // Fire modelGraphProcessed to trigger decoration & fitPaneGraph.
    el.dispatchEvent(new CustomEvent('modelGraphProcessed'));
    fixture.detectChanges();
    expect(el.setTensorDecorations).toHaveBeenCalledWith(expect.any(Array), 0);
    expect(el.setTensorDecorations).toHaveBeenCalledWith(expect.any(Array), 1);

    // Click reference tensor 'norm:0' to start drafting, then target 'attn:0' to confirm pairSave.
    el.dispatchEvent(
      new CustomEvent('tensorSelected', {
        detail: {
          paneIndex: 0,
          source: 'badge',
          bundleSize: 1,
          tensor: {graphId: 'ref-g', nodeId: 'norm', outputId: '0'},
        },
      }),
    );
    fixture.detectChanges();
    expect(fixture.componentInstance.draftSide()).toBe('reference');

    el.dispatchEvent(
      new CustomEvent('tensorSelected', {
        detail: {
          paneIndex: 1,
          source: 'badge',
          bundleSize: 1,
          tensor: {graphId: 'target-g', nodeId: 'attn', outputId: '0'},
        },
      }),
    );
    fixture.detectChanges();
    expect(savedPairs).toEqual([
      {
        ref: {signature: 'decode', node: 'norm', output: '0'},
        target: {signature: 'decode', node: 'attn', output: '0'},
      },
    ]);
    expect(fixture.componentInstance.draftSide()).toBeNull();

    // selectionDismissed cancels an active draft.
    el.dispatchEvent(
      new CustomEvent('tensorSelected', {
        detail: {
          paneIndex: 0,
          source: 'badge',
          bundleSize: 1,
          tensor: {graphId: 'ref-g', nodeId: 'norm', outputId: '0'},
        },
      }),
    );
    expect(fixture.componentInstance.draftSide()).toBe('reference');
    el.dispatchEvent(
      new CustomEvent('selectionDismissed', {
        detail: {paneIndex: 0, trigger: 'background'},
      }),
    );
    expect(fixture.componentInstance.draftSide()).toBeNull();

    // resetDefaults emits pairDelete for manual pairs.
    expect(mappingViews.at(-1)?.canResetDefaults).toBe(true);
    fixture.componentInstance.resetDefaults();
    expect(deletedPairs).toEqual([['manual-1']]);

    // resetView calls fitPaneGraph on both panes.
    el.fitPaneGraph.mockClear();
    fixture.componentInstance.resetView();
    expect(el.fitPaneGraph).toHaveBeenCalledWith(0, {duration: 0});
    expect(el.fitPaneGraph).toHaveBeenCalledWith(1, {duration: 0});

    // Escape with no active draft closes Mapping.
    document.dispatchEvent(new KeyboardEvent('keydown', {key: 'Escape'}));
    expect(closed).toBe(1);

    fixture.destroy();
  });
});
