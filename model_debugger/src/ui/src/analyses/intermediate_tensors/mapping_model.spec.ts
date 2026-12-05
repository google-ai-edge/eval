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

import {describe, expect, it} from 'vitest';
import type {ExecutionGraphNode} from '../../server/contracts/artifacts';
import type {GraphArchModel} from './graph_arch_data';
import {
  buildInitialUiState,
  buildMappingDetailsSections,
  buildMappingMetricRows,
  buildModelExplorerCollections,
  buildSyncNavigationV2,
  buildTensorDecorations,
  collectManualMappingPairs,
  computeAnchorGraphPairs,
  computeDraftPairInfo,
  computeIdenticalGraphPairs,
  normalizeCompositeLabel,
  parseMappingTensor,
  REF_COLLECTION_LABEL,
  resolvePairMetric,
  sliceExecutionGraphRegion,
  TARGET_COLLECTION_LABEL,
  type ExecutionGraphInput,
  type MappingRegionGraph,
} from './mapping_model';

function port(id: string, shape: string, extra: Array<{key: string; value: string}> = []) {
  return {
    id,
    attrs: [{key: 'tensor_shape', value: `float32[${shape}]`}, ...extra],
  };
}

function opNode(
  id: string,
  label: string,
  sources: Array<[string, string]>,
  ports: Array<{id: string; attrs?: Array<{key: string; value: string}>}>,
  namespace = 'model/layer_3/attn',
): ExecutionGraphNode {
  return {
    id,
    label,
    namespace,
    incomingEdges: sources.map(([sourceNodeId, sourceNodeOutputId], idx) => ({
      sourceNodeId,
      sourceNodeOutputId,
      targetNodeInputId: String(idx),
    })),
    outputsMetadata: ports,
  };
}

function makeRegion(id: string, pairInputs = false): MappingRegionGraph {
  return {
    id,
    signature: 'decode',
    runtime: 'LiteRT-LM',
    nodes: [
      opNode('boundary:inputs', 'GraphInputs', [], [port('0', '1,4,8')], ''),
      opNode('norm', 'RMSNorm', [['boundary:inputs', '0']], [port('0', '1,4,8')]),
      opNode(
        'attn',
        'Attention',
        [['norm', '0']],
        [port('0', '1,4,8', [{key: 'point_id', value: 'p-attn'}]), port('1', '1,4,4')],
      ),
      opNode(
        'add',
        'Add',
        [
          ['boundary:inputs', '0'],
          ['attn', '0'],
        ],
        [port('0', '1,4,8')],
      ),
      opNode('const', 'pseudo_const', [], [port('0', '8')], ''),
      opNode('out', 'GraphOutputs', [['add', '0']], [], ''),
    ],
    mappingPresentation: {
      pairInputs,
      anchors: {
        norm_out: {outputNode: 'norm', outputPort: '0'},
        attn_out: {outputNode: 'attn', outputPort: '0'},
        output: {outputNode: 'add', outputPort: '0', expandedGroups: ['layer_3/attn']},
      },
    },
  };
}

describe('mapping_model', () => {
  it('normalizes stablehlo_composite labels from vhlo string attrs', () => {
    expect(
      normalizeCompositeLabel({
        id: '1',
        label: 'stablehlo_composite',
        attrs: [{key: 'name', value: '#vhlo.string_v1<"odml.rms_norm">'}],
      }),
    ).toBe('odml.rms_norm');
    expect(normalizeCompositeLabel({id: '2', label: 'Add', attrs: []})).toBe('Add');
  });

  it('slices a block region with localized namespaces and boundary nodes', () => {
    const fullGraph: ExecutionGraphInput = {
      id: 'art::decode',
      signature: 'decode',
      runtime: 'LiteRT-LM',
      nodes: [
        opNode('prev', 'PrevOp', [], [port('0', '1,4,8')], 'root/layer_2/mlp'),
        opNode(
          'n1',
          'stablehlo_composite',
          [['prev', '0']],
          [port('0', '1,4,8')],
          'root/layer_3/attn',
        ),
        opNode('n2', 'Add', [['n1', '0']], [port('0', '1,4,8')], 'root/layer_3/attn'),
        opNode('next', 'NextOp', [['n2', '0']], [port('0', '1,4,8')], 'root/layer_3/mlp'),
      ],
    };
    fullGraph.nodes[1].attrs = [{key: 'name', value: '#vhlo.string_v1<"odml.rms_norm">'}];

    const region = sliceExecutionGraphRegion({
      graph: fullGraph,
      layer: 3,
      blockName: 'Attention',
      scope: 'layer_3',
      anchors: {
        end_anchor: {node: 'n2', output: '0', point: 'decode:n2:0'},
      },
      entryAnchor: 'end_anchor',
      block: {
        block: 'Attention',
        from: null,
        to: 'end_anchor',
        by: 'anchors',
        nodes: ['n1', 'n2'],
        reason: '',
      },
      endBinding: {node: 'n2', output: '0', point: 'decode:n2:0'},
    });

    expect(region.id).toBe('art::decode::layer_3::Attention');
    expect(region.nodes.map((n) => n.id)).toEqual([
      'boundary:inputs',
      'n1',
      'n2',
      'boundary:outputs',
    ]);
    expect(region.nodes[1].label).toBe('odml.rms_norm');
    expect(region.nodes[1].namespace).toBe('layer_3/attn');
    expect(region.nodes[1].incomingEdges?.[0].sourceNodeId).toBe('boundary:inputs');
    expect(region.nodes[3].incomingEdges?.[0].sourceNodeId).toBe('n2');
    expect(region.mappingPresentation.anchors['end_anchor']).toEqual({
      outputNode: 'n2',
      outputPort: '0',
      expandedGroups: ['layer_3/attn'],
    });
  });

  it('pairs identical graphs on pairable outputs only and rejects differing graphs', () => {
    const region = makeRegion('layer');
    const pairs = computeIdenticalGraphPairs(region, region, 'output');
    expect(pairs.map((p) => p.reference.id)).toEqual([
      'layer::norm::0',
      'layer::attn::0',
      'layer::attn::1',
      'layer::add::0',
    ]);
    expect(pairs.every((p) => p.reference.id === p.target.id && p.origin === 'automatic')).toBe(
      true,
    );
    expect(pairs.filter((p) => p.anchor).map((p) => [p.reference.node, p.anchor])).toEqual([
      ['add', 'output'],
    ]);
    expect(pairs[2].reference.shape).toEqual(['1', '4', '4']);
    expect(pairs[2].reference.dtype).toBe('float32');

    const withInputs = makeRegion('layer', true);
    expect(computeIdenticalGraphPairs(withInputs, withInputs, 'output').length).toBe(
      pairs.length + 1,
    );
    expect(computeIdenticalGraphPairs(region, {...region, id: 'other'}, 'output')).toEqual([]);
    expect(
      computeIdenticalGraphPairs(region, {...region, nodes: region.nodes.slice(1)}, 'output'),
    ).toEqual([]);
  });

  it('pairs distinct graphs by shared anchors and cross-runtime pointPairs without duplicates', () => {
    const ref = makeRegion('layer');
    const target = makeRegion('other-runtime');
    target.mappingPresentation.anchors = {
      attn_out: {outputNode: 'attn', outputPort: '0'},
      output: {outputNode: 'add', outputPort: '0'},
      only_here: {outputNode: 'norm', outputPort: '0'},
    };

    const anchored = computeAnchorGraphPairs(ref, target, 'output');
    expect(anchored.map((p) => [p.reference.id, p.target.id, p.anchor])).toEqual([
      ['layer::attn::0', 'other-runtime::attn::0', null],
      ['layer::add::0', 'other-runtime::add::0', 'output'],
    ]);

    ref.nodes[2].outputsMetadata![1].attrs!.push({key: 'point_id', value: 'p-attn-1-ref'});
    target.nodes[2].outputsMetadata![1].attrs!.push({key: 'point_id', value: 'p-attn-1'});
    const pointed = computeAnchorGraphPairs(ref, target, 'output', {
      'p-attn-1-ref': 'p-attn-1',
      'p-attn': 'p-attn',
    });
    expect(pointed.map((p) => [p.reference.id, p.target.id])).toEqual([
      ['layer::attn::0', 'other-runtime::attn::0'],
      ['layer::add::0', 'other-runtime::add::0'],
      ['layer::attn::1', 'other-runtime::attn::1'],
    ]);
  });

  it('computes draft pair conflicts and existing-pair detection', () => {
    const ref = makeRegion('layer');
    const pairs = computeIdenticalGraphPairs(ref, ref, 'output');
    const r0 = parseMappingTensor(ref, ref.nodes[1], ref.nodes[1].outputsMetadata![0]);
    const t1 = parseMappingTensor(ref, ref.nodes[2], ref.nodes[2].outputsMetadata![0]);

    expect(computeDraftPairInfo(null, {reference: r0, target: t1}, pairs)).toBeNull();
    expect(computeDraftPairInfo('reference', {reference: r0, target: t1}, pairs)).toEqual({
      reference: 'norm:0',
      target: 'attn:0',
      ready: true,
      existing: false,
      conflicts: 2,
    });
    expect(computeDraftPairInfo('reference', {reference: r0, target: r0}, pairs)).toEqual({
      reference: 'norm:0',
      target: 'norm:0',
      ready: true,
      existing: true,
      conflicts: 1,
    });
  });

  it('collects manual pairs matching both shown regions and resolves their tag metrics', () => {
    const ref = makeRegion('ref-graph');
    const target = makeRegion('target-graph');
    const manual = collectManualMappingPairs(ref, target, [
      {
        id: 'm1',
        label: 'norm <-> attn',
        ref: {signature: 'decode', node: 'norm', output: '0', point: 'decode:norm:0'},
        target: {signature: 'decode', node: 'attn', output: '0', point: 'decode:attn:0'},
        tag: {
          value: 0.992,
          text: '0.992',
          bg: '#e8f0fe',
          fg: '#1a73e8',
          title: 'Cosine 0.992',
          observed: true,
          shape: '1,4,8',
          source: 'norm',
        },
      },
    ]);
    expect(manual.length).toBe(1);
    expect(manual[0].manualId).toBe('m1');
    expect(resolvePairMetric(manual[0], ref, target, undefined)).toEqual({
      state: 'ready',
      value: 0.992,
      text: '0.992',
      bg: '#e8f0fe',
      fg: '#1a73e8',
      label: 'Cosine 0.992',
    });
  });

  it('builds Model Explorer v2 collections, UI state, SyncNavigation v2, and TensorDecorations', () => {
    const ref = makeRegion('ref-g');
    const target = makeRegion('target-g');
    target.runtime = 'PyTorch';
    const pairs = computeAnchorGraphPairs(ref, target, 'output');

    const collections = buildModelExplorerCollections(ref, target);
    expect(collections.map((c) => c.label)).toEqual([
      REF_COLLECTION_LABEL,
      TARGET_COLLECTION_LABEL,
    ]);

    const uiState = buildInitialUiState(ref, target, 'output');
    expect(uiState.layout).toBe('columns');
    expect(uiState.baselinePaneIndex).toBe(0);
    expect(uiState.paneStates.length).toBe(2);
    expect(uiState.paneStates[0].deepestExpandedGroupNodeIds).toEqual(['layer_3/attn___group___']);

    const sync = buildSyncNavigationV2(ref, target, pairs);
    expect(sync?.version).toBe(2);
    expect(sync?.showDiffHighlights).toBe(true);
    expect(sync?.mappings?.[0].entries.length).toBe(pairs.length * 2);
    const portEntries = sync!.mappings![0].entries.filter((e) => e.from[0].outputId != null);
    expect(portEntries.length).toBe(pairs.length);

    const mockModel = {
      points: {
        ref: {
          'p-attn': {
            value: 0.941,
            text: '0.941',
            bg: '#fef7e0',
            fg: '#b06000',
            title: 'Cosine 0.941',
            observed: true,
            shape: '1,4,8',
            source: 'attn',
          },
        },
        target: {},
      },
      pointPairs: {'p-attn': 'p-attn'},
      notObserved: 'not captured',
    } as unknown as GraphArchModel;

    const decorations = buildTensorDecorations({
      side: 'reference',
      region: ref,
      refRegion: ref,
      targetRegion: target,
      pairs,
      selected: {reference: pairs[1].reference, target: null},
      draftSide: 'reference',
      model: mockModel,
    });

    const boundaryDec = decorations.find((d) => d.tensor.nodeId === 'boundary:inputs');
    expect(boundaryDec?.disabled).toBe(true);

    const attnDec = decorations.find(
      (d) => d.tensor.nodeId === 'attn' && d.tensor.outputId === '0',
    );
    expect(attnDec?.glyphVariant).toBe('filled');
    expect(attnDec?.badgeText).toBe('0.941');
    expect(attnDec?.badgeBgColor).toBe('#fef7e0');
    expect(attnDec?.edgeHighlight).toBe(true);

    // Target side in candidate mode gets dashed outline + link actionIcon.
    const targetDecs = buildTensorDecorations({
      side: 'target',
      region: target,
      refRegion: ref,
      targetRegion: target,
      pairs,
      selected: {reference: pairs[1].reference, target: null},
      draftSide: 'reference',
      model: mockModel,
    });
    const currentMatchDec = targetDecs.find(
      (d) => d.tensor.nodeId === 'attn' && d.tensor.outputId === '0',
    );
    expect(currentMatchDec?.statusText).toBe('Current match');
    const otherCandidateDec = targetDecs.find(
      (d) => d.tensor.nodeId === 'norm' && d.tensor.outputId === '0',
    );
    expect(otherCandidateDec?.actionIcon).toBe('link');
    expect(otherCandidateDec?.outlineStyle).toBe('dashed');

    const rows = buildMappingMetricRows({
      refGraph: ref,
      targetGraph: target,
      pairs,
      selected: {reference: pairs[1].reference, target: null},
      model: mockModel,
    });
    expect(rows.some((r) => r.referenceId === 'ref-g::attn::0' && r.selected)).toBe(true);

    const sections = buildMappingDetailsSections({
      context: {
        layer: 3,
        block: 'Attention',
        anchor: 'output',
        label: 'Attention output',
        title: 'Layer 3 · Attention',
        stage: 'decode',
      },
      refGraph: ref,
      targetGraph: target,
      pairs,
      provenance: 'LiteRT-LM vs PyTorch',
    });
    expect(sections[0].label).toBe('Pairing');
    expect(sections[0].items.find((i) => i.label === 'Pairs')?.value).toBe(String(pairs.length));
  });
});
