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
 * Pure domain model for the Intermediate Tensors execution-graph Mapping view.
 *
 * Owns region slicing, tensor metadata extraction, automatic & manual tensor
 * pairing, server-metric resolution, draft-pair state transitions, and
 * translation into Model Explorer v2 Custom Element inputs (`GraphCollection`,
 * `SyncNavigationData` v2, `TensorDecoration[]`, and `VisualizerUiState`).
 */

import type {BlockRegion, ExecutionGraphNode} from '../../server/contracts/artifacts';
import type {
  GraphArchBinding,
  GraphArchModel,
  GraphArchTag,
  GraphManualPair,
  GraphSide,
} from './graph_arch_data';
import type {GraphArchSection, GraphTensorPair} from './intermediate_graph_arch';
import type {
  ModelExplorerGraphCollection,
  ModelExplorerSyncNavigationData,
  ModelExplorerSyncNavigationEntryV2,
  ModelExplorerTensorDecoration,
  ModelExplorerVisualizerUiState,
} from './model_explorer_types';

/** Which comparison pane a Mapping tensor or region belongs to. */
export type MappingSide = 'reference' | 'target';

/** Placement of one skeleton anchor inside a sliced execution-graph region. */
export interface MappingAnchorPlacement {
  outputNode?: string;
  outputPort?: string;
  expandedGroups?: string[];
}

/** Presentation metadata attached to a sliced execution-graph region. */
export interface MappingPresentation {
  anchors: Record<string, MappingAnchorPlacement>;
  note?: string;
  expandedGroups?: string[];
  pairInputs?: boolean;
  nativeStyle?: boolean;
}

/** Signature-level execution graph delivered by the server before region slicing. */
export interface ExecutionGraphInput {
  id: string;
  signature: string;
  runtime: string;
  sourceGraph?: string;
  nodes: ExecutionGraphNode[];
}

/** Execution-graph region sliced for one Layer Arch block, ready for Mapping. */
export interface MappingRegionGraph extends ExecutionGraphInput {
  mappingPresentation: MappingPresentation;
}

/** Parsed metadata for one operator output tensor in a Mapping region. */
export interface MappingTensor {
  id: string;
  displayLabel: string;
  name: string;
  dtype: string;
  shape: string[];
  sourceGraph: string;
  node: string;
  port: string;
  boundary: boolean;
}

/** Resolved server metric or observation status for a tensor or tensor pair. */
export interface MappingPairMetric {
  state: 'unpaired' | 'unobserved' | 'unobservable' | 'missing' | 'pending' | 'ready';
  value: number | null;
  text: string;
  label: string;
  bg?: string;
  fg?: string;
}

/** One Reference-to-Target tensor correspondence (automatic or manual). */
export interface MappingPair {
  reference: MappingTensor;
  target: MappingTensor;
  origin: 'automatic' | 'manual';
  manualId?: string;
  anchor: string | null;
  anchors: string[];
  semanticLabel: string | null;
  tag?: GraphArchTag;
}

/** Semantic block and layer context for an open Mapping view. */
export interface MappingContext {
  layer: number;
  block: string;
  anchor: string;
  label: string;
  title: string;
  stage: string;
  configurationScope?: string;
}

/** Status of an in-progress manual pair draft before confirmation. */
export interface MappingDraftInfo {
  reference: string;
  target: string;
  ready: boolean;
  existing: boolean;
  conflicts: number;
}

/** Currently selected tensor on each side of the Mapping view. */
export interface MappingSelection {
  reference: MappingTensor | null;
  target: MappingTensor | null;
}

const NON_PAIRABLE_LABELS = new Set(['GraphOutputs', 'pseudo_const']);
const VHLO_STRING_RE = /^#vhlo\.string_v1<"(.*)">$/;

/** Maps UI side ('reference' | 'target') to server GraphSide ('ref' | 'target'). */
export function toGraphSide(side: MappingSide): GraphSide {
  return side === 'reference' ? 'ref' : 'target';
}

/** Normalizes StableHLO composite node labels to their composite op name. */
export function normalizeCompositeLabel(node: ExecutionGraphNode): string {
  if (node.label !== 'stablehlo_composite') {
    return node.label;
  }
  const raw = (node.attrs ?? []).find((a) => a.key === 'name')?.value?.trim() ?? '';
  const match = raw.match(VHLO_STRING_RE);
  return (match ? match[1] : raw).trim() || node.label;
}

/**
 * Slices a block's region out of a signature's execution graph, localizing
 * namespaces to the layer scope and wrapping external inputs/outputs as
 * synthetic `boundary:inputs` / `boundary:outputs` nodes.
 */
export function sliceExecutionGraphRegion(input: {
  graph: ExecutionGraphInput;
  layer: number;
  blockName: string;
  scope: string | undefined;
  anchors: Record<string, GraphArchBinding>;
  entryAnchor: string;
  block: BlockRegion | undefined;
  endBinding: GraphArchBinding | null;
}): MappingRegionGraph {
  const {graph, layer, blockName, scope, anchors, entryAnchor, block, endBinding} = input;
  const regionId = `${graph.id}::layer_${layer}::${blockName || ''}`;

  if (!scope) {
    return {
      ...graph,
      id: regionId,
      nodes: [],
      mappingPresentation: {anchors: {}},
    };
  }
  if (!block) {
    return {
      ...graph,
      id: regionId,
      nodes: [],
      mappingPresentation: {
        anchors: {},
        note: 'The server gives no region of this block.',
      },
    };
  }

  const scopeParts = scope.split('/');
  const wanted = new Set(block.nodes);
  const selected = graph.nodes.filter(
    (node) =>
      wanted.has(node.id) && !['GraphInputs', 'GraphOutputs', 'pseudo_const'].includes(node.label),
  );
  const note = block.reason || '';
  if (!selected.length) {
    return {
      ...graph,
      id: regionId,
      nodes: [],
      mappingPresentation: {anchors: {}, note},
    };
  }

  const localNamespace = (namespace: string | undefined): string => {
    const parts = (namespace || '').split('/');
    const at = parts.findIndex((_, i) => scopeParts.every((part, j) => parts[i + j] === part));
    return at < 0 ? namespace || '' : parts.slice(at).join('/');
  };

  const ids = new Set(selected.map((n) => n.id));
  const byId = new Map(graph.nodes.map((n) => [n.id, n]));
  const inputs = new Map<string, {id: string; attrs?: Array<{key: string; value: string}>}>();

  const nodes: ExecutionGraphNode[] = selected.map((node) => ({
    ...node,
    label: normalizeCompositeLabel(node),
    namespace: localNamespace(node.namespace),
    subgraphIds: [],
    incomingEdges: (node.incomingEdges ?? []).map((edge) => {
      if (ids.has(edge.sourceNodeId)) {
        return edge;
      }
      const key = `${edge.sourceNodeId}::${edge.sourceNodeOutputId}`;
      if (!inputs.has(key)) {
        const meta = byId
          .get(edge.sourceNodeId)
          ?.outputsMetadata?.find((p) => p.id === edge.sourceNodeOutputId);
        inputs.set(key, {...meta, id: String(inputs.size)});
      }
      return {
        ...edge,
        sourceNodeId: 'boundary:inputs',
        sourceNodeOutputId: inputs.get(key)!.id,
      };
    }),
  }));

  const outputs = new Map<
    string,
    {sourceNodeId: string; sourceNodeOutputId: string; targetNodeInputId: string}
  >();
  for (const node of graph.nodes) {
    if (!ids.has(node.id)) {
      for (const edge of node.incomingEdges ?? []) {
        if (ids.has(edge.sourceNodeId)) {
          outputs.set(`${edge.sourceNodeId}::${edge.sourceNodeOutputId}`, edge);
        }
      }
    }
  }

  nodes.unshift({
    id: 'boundary:inputs',
    label: 'Inputs',
    namespace: '',
    attrs: [],
    incomingEdges: [],
    outputsMetadata: [...inputs.values()],
  });
  nodes.push({
    id: 'boundary:outputs',
    label: 'Outputs',
    namespace: '',
    attrs: [],
    outputsMetadata: [],
    incomingEdges: [...outputs.values()].map((e, i) => ({
      sourceNodeId: e.sourceNodeId,
      sourceNodeOutputId: e.sourceNodeOutputId,
      targetNodeInputId: String(i),
    })),
  });

  const placed: Record<string, MappingAnchorPlacement> = {};
  for (const [id, at] of Object.entries(anchors)) {
    if (ids.has(at.node)) {
      placed[id] = {outputNode: at.node, outputPort: at.output};
    }
  }

  const inside = (at: GraphArchBinding | null): GraphArchBinding | null =>
    at && ids.has(at.node) ? at : null;
  const shown = inside(endBinding) ?? Object.values(anchors).find((a) => ids.has(a.node)) ?? null;
  const shownNamespace = shown ? localNamespace(byId.get(shown.node)?.namespace) : '';
  if (entryAnchor) {
    placed[entryAnchor] = {
      ...(shown ? {outputNode: shown.node, outputPort: shown.output} : {}),
      expandedGroups: shownNamespace ? [shownNamespace] : [],
    };
  }

  return {
    ...graph,
    id: regionId,
    nodes,
    mappingPresentation: {
      anchors: placed,
      note,
      ...(shown ? {} : {expandedGroups: [scope]}),
    },
  };
}

/** Whether a node's outputs can participate in tensor pairing. */
export function isPairableMappingNode(
  graph: MappingRegionGraph,
  node: ExecutionGraphNode,
): boolean {
  if (NON_PAIRABLE_LABELS.has(node.label)) {
    return false;
  }
  const isBoundary = node.id.startsWith('boundary:') || node.label === 'GraphInputs';
  return !isBoundary || !!graph.mappingPresentation?.pairInputs;
}

/** Parses one node output port into a typed `MappingTensor`. */
export function parseMappingTensor(
  graph: MappingRegionGraph,
  node: ExecutionGraphNode,
  port: {id: string; attrs?: Array<{key: string; value: string}>},
): MappingTensor {
  const attrs = Object.fromEntries((port.attrs ?? []).map((a) => [a.key, a.value]));
  const shapeStr = String(attrs['tensor_shape'] ?? attrs['shape'] ?? '');
  const match = shapeStr.match(/^([^\[]*)\[(.*)\]$/);
  const displayLabel =
    attrs['tensor_index'] != null ? `t${attrs['tensor_index']}` : `${node.id}:${port.id}`;
  const isBoundary =
    node.label === 'pseudo_const' ||
    ((node.id.startsWith('boundary:') || node.label === 'GraphInputs') &&
      !graph.mappingPresentation?.pairInputs);
  return {
    id: `${graph.id}::${node.id}::${port.id}`,
    displayLabel,
    name: attrs['tensor_name'] || attrs['name'] || displayLabel,
    dtype: match?.[1] || 'unknown',
    shape: match ? match[2].split(',') : shapeStr ? [shapeStr] : [],
    sourceGraph:
      (typeof node['sourceGraph'] === 'string' ? node['sourceGraph'] : '') ||
      graph.sourceGraph ||
      graph.runtime ||
      graph.id,
    node: node.id,
    port: port.id,
    boundary: isBoundary,
  };
}

/** Pairs every output of two identical graphs by exact node & output identity. */
export function computeIdenticalGraphPairs(
  reference: MappingRegionGraph | null,
  target: MappingRegionGraph | null,
  entryAnchor: string,
): MappingPair[] {
  if (
    !reference ||
    !target ||
    reference.id !== target.id ||
    JSON.stringify(reference.nodes) !== JSON.stringify(target.nodes)
  ) {
    return [];
  }
  const anchorsMap = reference.mappingPresentation?.anchors ?? {};
  const entry = anchorsMap[entryAnchor];
  const pairs: MappingPair[] = [];
  for (const node of reference.nodes) {
    if (!isPairableMappingNode(reference, node)) {
      continue;
    }
    for (const port of node.outputsMetadata ?? []) {
      const semantic = entry?.outputNode === node.id && entry.outputPort === port.id;
      const matchedAnchors = Object.entries(anchorsMap)
        .filter(([, e]) => e.outputNode === node.id && e.outputPort === port.id)
        .map(([key]) => key);
      pairs.push({
        reference: parseMappingTensor(reference, node, port),
        target: parseMappingTensor(target, node, port),
        origin: 'automatic',
        anchor: semantic ? entryAnchor : null,
        anchors: matchedAnchors,
        semanticLabel: null,
      });
    }
  }
  return pairs;
}

/**
 * Pairs two distinct graphs (different models or runtimes) at shared skeleton
 * anchors and server-provided cross-runtime `pointPairs`.
 */
export function computeAnchorGraphPairs(
  reference: MappingRegionGraph | null,
  target: MappingRegionGraph | null,
  entryAnchor: string,
  pointPairs: Record<string, string> = {},
): MappingPair[] {
  if (!reference || !target) {
    return [];
  }
  const refAnchors = reference.mappingPresentation?.anchors ?? {};
  const targetAnchors = target.mappingPresentation?.anchors ?? {};
  const pairs: MappingPair[] = [];

  for (const [key, r] of Object.entries(refAnchors)) {
    const t = targetAnchors[key];
    if (!r?.outputNode || !t?.outputNode) {
      continue;
    }
    const rn = reference.nodes.find((n) => n.id === r.outputNode);
    const tn = target.nodes.find((n) => n.id === t.outputNode);
    const rp = rn?.outputsMetadata?.find((p) => p.id === r.outputPort);
    const tp = tn?.outputsMetadata?.find((p) => p.id === t.outputPort);
    if (!rn || !tn || !rp || !tp) {
      continue;
    }
    pairs.push({
      reference: parseMappingTensor(reference, rn, rp),
      target: parseMappingTensor(target, tn, tp),
      origin: 'automatic',
      anchor: key === entryAnchor ? key : null,
      anchors: [key],
      semanticLabel: null,
    });
  }

  const findPortByPointId = (
    graph: MappingRegionGraph,
    pointId: string,
  ): [ExecutionGraphNode, {id: string; attrs?: Array<{key: string; value: string}>}] | null => {
    for (const node of graph.nodes) {
      for (const port of node.outputsMetadata ?? []) {
        if ((port.attrs ?? []).some((a) => a.key === 'point_id' && a.value === pointId)) {
          return [node, port];
        }
      }
    }
    return null;
  };

  const taken = new Set(pairs.map((p) => p.reference.id));
  for (const [refPoint, targetPoint] of Object.entries(pointPairs)) {
    const r = findPortByPointId(reference, refPoint);
    const t = findPortByPointId(target, targetPoint);
    if (!r || !t) {
      continue;
    }
    const refTensor = parseMappingTensor(reference, r[0], r[1]);
    if (taken.has(refTensor.id)) {
      continue;
    }
    taken.add(refTensor.id);
    pairs.push({
      reference: refTensor,
      target: parseMappingTensor(target, t[0], t[1]),
      origin: 'automatic',
      anchor: null,
      anchors: [],
      semanticLabel: null,
    });
  }
  return pairs;
}

/** Computes automatic pairs: identical graph identity/topology first, else anchors + pointPairs. */
export function resolveAutomaticPairs(
  reference: MappingRegionGraph | null,
  target: MappingRegionGraph | null,
  entryAnchor: string,
  pointPairs: Record<string, string> = {},
): MappingPair[] {
  const identical = computeIdenticalGraphPairs(reference, target, entryAnchor);
  return identical.length
    ? identical
    : computeAnchorGraphPairs(reference, target, entryAnchor, pointPairs);
}

/** Filters server-stored manual pairs to those whose tensors exist in both shown regions. */
export function collectManualMappingPairs(
  reference: MappingRegionGraph | null,
  target: MappingRegionGraph | null,
  manualPairs: GraphManualPair[],
): MappingPair[] {
  if (!reference || !target) {
    return [];
  }
  const found: MappingPair[] = [];
  for (const m of manualPairs) {
    if (m.ref.signature !== reference.signature || m.target.signature !== target.signature) {
      continue;
    }
    const rn = reference.nodes.find(
      (n) => n.id === m.ref.node && isPairableMappingNode(reference, n),
    );
    const tn = target.nodes.find((n) => n.id === m.target.node && isPairableMappingNode(target, n));
    const rp = rn?.outputsMetadata?.find((p) => p.id === m.ref.output);
    const tp = tn?.outputsMetadata?.find((p) => p.id === m.target.output);
    if (!rn || !tn || !rp || !tp) {
      continue;
    }
    found.push({
      reference: parseMappingTensor(reference, rn, rp),
      target: parseMappingTensor(target, tn, tp),
      origin: 'manual',
      manualId: m.id,
      anchor: null,
      anchors: [],
      semanticLabel: m.label,
      tag: m.tag,
    });
  }
  return found;
}

function tensorAttrs(
  graph: MappingRegionGraph | null,
  tensor: MappingTensor,
): Record<string, string> {
  const node = graph?.nodes.find((n) => n.id === tensor.node);
  const port = node?.outputsMetadata?.find((p) => p.id === tensor.port);
  return Object.fromEntries((port?.attrs ?? []).map((a) => [a.key, a.value]));
}

/** Resolves a single tensor's server observation state at the current column. */
export function resolvePointMetric(
  side: MappingSide,
  tensor: MappingTensor,
  graph: MappingRegionGraph | null,
  model: GraphArchModel | undefined,
): MappingPairMetric {
  const facts = tensorAttrs(graph, tensor);
  if (!facts['point_id']) {
    return {
      state: 'unobservable',
      value: null,
      text: '',
      label: `Not observable · ${facts['reason'] || 'no tap point of the model'}`,
    };
  }
  if (facts['observable'] === 'false') {
    return {
      state: 'unobservable',
      value: null,
      text: '',
      label: `Not observable · ${facts['reason'] || ''}`,
    };
  }
  const tag = model?.points?.[toGraphSide(side)]?.[facts['point_id']];
  if (!tag) {
    return {
      state: 'unobserved',
      value: null,
      text: '',
      label: `Not observed · ${model?.notObserved || ''}`,
    };
  }
  return tag.value === null
    ? {state: 'missing', value: null, text: '—', label: tag.title}
    : {
        state: 'ready',
        value: tag.value,
        text: tag.text,
        bg: tag.bg,
        fg: tag.fg,
        label: tag.title,
      };
}

/** Resolves a pair's server metric value at the current column. */
export function resolvePairMetric(
  pair: MappingPair | null,
  refGraph: MappingRegionGraph | null,
  targetGraph: MappingRegionGraph | null,
  model: GraphArchModel | undefined,
): MappingPairMetric {
  if (!pair?.reference || !pair?.target) {
    return {state: 'unpaired', value: null, text: '', label: 'Unpaired'};
  }
  if (pair.origin === 'manual') {
    const tag = pair.tag;
    if (!tag || tag.value === null || tag.value === undefined) {
      return {state: 'missing', value: null, text: '—', label: tag?.title || 'No value'};
    }
    return {
      state: 'ready',
      value: tag.value,
      text: tag.text,
      bg: tag.bg,
      fg: tag.fg,
      label: tag.title,
    };
  }
  const same =
    pair.reference.node === pair.target.node &&
    pair.reference.port === pair.target.port &&
    (!refGraph || !targetGraph || refGraph.signature === targetGraph.signature);
  const refPointId = tensorAttrs(refGraph, pair.reference)['point_id'];
  const targetPointId = tensorAttrs(targetGraph, pair.target)['point_id'];
  const compared = !same && !!refPointId && model?.pointPairs?.[refPointId] === targetPointId;
  if (!same && !compared) {
    return {
      state: 'missing',
      value: null,
      text: '—',
      label:
        'No value: the server compares a point only with the point it pairs it with on the other side',
    };
  }
  return resolvePointMetric('reference', pair.reference, refGraph, model);
}

/** Computes draft-pair status (ready, existing, conflict count) for the active draft. */
export function computeDraftPairInfo(
  draftSide: MappingSide | null,
  selected: MappingSelection,
  pairs: MappingPair[],
): MappingDraftInfo | null {
  if (!draftSide) {
    return null;
  }
  const {reference, target} = selected;
  const ready = !!reference && !!target;
  const existing =
    ready && pairs.some((p) => p.reference.id === reference.id && p.target.id === target.id);
  const conflicts = ready
    ? pairs.filter((p) => p.reference.id === reference.id || p.target.id === target.id).length
    : 0;
  return {
    reference: reference?.displayLabel ?? '',
    target: target?.displayLabel ?? '',
    ready,
    existing,
    conflicts,
  };
}

/** Builds the Details-panel rows listing all paired and unpaired pairable tensors. */
export function buildMappingMetricRows(input: {
  refGraph: MappingRegionGraph | null;
  targetGraph: MappingRegionGraph | null;
  pairs: MappingPair[];
  selected: MappingSelection;
  model: GraphArchModel | undefined;
}): GraphTensorPair[] {
  const {refGraph, targetGraph, pairs, selected, model} = input;
  const formatSource = (t: MappingTensor): string =>
    [t.sourceGraph, t.name || t.displayLabel].filter(Boolean).join(' › ');
  const formatShape = (t: MappingTensor): string => `[${t.shape.join(', ')}]`;
  const toRowMetric = (m: MappingPairMetric): GraphTensorPair['metric'] => {
    if (m.state === 'unobserved' || m.state === 'unobservable') {
      return {state: 'missing', text: m.text || '—', label: m.label};
    }
    return {
      state: m.state,
      text: m.text,
      label: m.label,
      ...(m.bg ? {bg: m.bg} : {}),
      ...(m.fg ? {fg: m.fg} : {}),
    };
  };

  const rows: GraphTensorPair[] = pairs.map((p) => ({
    referenceSource: formatSource(p.reference),
    targetSource: formatSource(p.target),
    referenceShape: formatShape(p.reference),
    targetShape: formatShape(p.target),
    referenceId: p.reference.id,
    targetId: p.target.id,
    reference: p.reference.displayLabel,
    target: p.target.displayLabel,
    referenceName: p.reference.name,
    targetName: p.target.name,
    selected: p.reference.id === selected.reference?.id || p.target.id === selected.target?.id,
    ...(p.manualId ? {manualId: p.manualId} : {}),
    metric: toRowMetric(resolvePairMetric(p, refGraph, targetGraph, model)),
  }));

  const addUnpaired = (side: MappingSide, graph: MappingRegionGraph | null): void => {
    if (!graph) {
      return;
    }
    for (const node of graph.nodes) {
      if (!isPairableMappingNode(graph, node)) {
        continue;
      }
      for (const port of node.outputsMetadata ?? []) {
        const tensor = parseMappingTensor(graph, node, port);
        if (pairs.some((p) => p[side].id === tensor.id)) {
          continue;
        }
        const base: GraphTensorPair = {
          referenceId: '',
          targetId: '',
          reference: '—',
          target: '—',
          referenceName: '',
          targetName: '',
          selected: selected[side]?.id === tensor.id,
          metric: {state: 'unpaired', text: 'Unpaired', label: 'Unpaired'},
        };
        if (side === 'reference') {
          base.referenceId = tensor.id;
          base.reference = tensor.displayLabel;
          base.referenceName = tensor.name;
          base.referenceSource = formatSource(tensor);
          base.referenceShape = formatShape(tensor);
        } else {
          base.targetId = tensor.id;
          base.target = tensor.displayLabel;
          base.targetName = tensor.name;
          base.targetSource = formatSource(tensor);
          base.targetShape = formatShape(tensor);
        }
        rows.push(base);
      }
    }
  };
  addUnpaired('reference', refGraph);
  addUnpaired('target', targetGraph);

  const indexOrder = (graph: MappingRegionGraph | null): Map<string, number> =>
    new Map(
      (graph?.nodes ?? [])
        .flatMap((n) => (n.outputsMetadata ?? []).map((p) => `${graph!.id}::${n.id}::${p.id}`))
        .map((id, index) => [id, index]),
    );
  const refOrder = indexOrder(refGraph);
  const targetOrder = indexOrder(targetGraph);
  return rows.sort(
    (a, b) =>
      (refOrder.get(a.referenceId) ?? targetOrder.get(a.targetId) ?? Infinity) -
      (refOrder.get(b.referenceId) ?? targetOrder.get(b.targetId) ?? Infinity),
  );
}

/** Builds the Details-panel summary section for an active Mapping view. */
export function buildMappingDetailsSections(input: {
  context: MappingContext;
  refGraph: MappingRegionGraph | null;
  targetGraph: MappingRegionGraph | null;
  pairs: MappingPair[];
  provenance: string;
}): GraphArchSection[] {
  const {context, refGraph, targetGraph, pairs, provenance} = input;
  return [
    {
      label: 'Pairing',
      items: [
        {label: 'Arch output', value: context.label},
        {label: 'Stage', value: context.stage === 'any' ? 'Shared lookup' : context.stage},
        {
          label: 'Source',
          value: [
            refGraph?.runtime || 'No reference graph',
            targetGraph?.runtime || 'No target graph',
          ].join(' · '),
        },
        {label: 'Metric source', value: provenance || 'No comparison data'},
        {label: 'Pairs', value: String(pairs.length)},
        {
          label: 'Method',
          value: pairs.every((p) => p.origin === 'automatic')
            ? 'Automatic · identical graph, node and output port'
            : 'Includes pairs made by hand, kept by the server for these two models',
        },
      ],
    },
  ];
}

// ---------------------------------------------------------------------------
// Model Explorer v2 Custom Element Adapters
// ---------------------------------------------------------------------------

/** Collection label for pane 0 (Reference) in Model Explorer. */
export const REF_COLLECTION_LABEL = 'Reference';
/** Collection label for pane 1 (Target) in Model Explorer. */
export const TARGET_COLLECTION_LABEL = 'Target';

/** Distinct Model Explorer graphId per pane (avoids collisions when both sides load one model). */
export function paneGraphId(side: MappingSide, region: MappingRegionGraph): string {
  return `${side === 'reference' ? 'ref' : 'target'}::${region.id}`;
}

/** Builds the 2-collection input for a 2-pane `<model-explorer-visualizer>`. */
export function buildModelExplorerCollections(
  refRegion: MappingRegionGraph | null,
  targetRegion: MappingRegionGraph | null,
): ModelExplorerGraphCollection[] {
  const collections: ModelExplorerGraphCollection[] = [];
  if (refRegion && refRegion.nodes.length > 0) {
    collections.push({
      label: REF_COLLECTION_LABEL,
      graphs: [{id: paneGraphId('reference', refRegion), nodes: refRegion.nodes}],
    });
  }
  if (targetRegion && targetRegion.nodes.length > 0) {
    collections.push({
      label: TARGET_COLLECTION_LABEL,
      graphs: [{id: paneGraphId('target', targetRegion), nodes: targetRegion.nodes}],
    });
  }
  return collections;
}

/** Builds the initial 2-pane UI state with baseline pane 0 and expanded groups. */
export function buildInitialUiState(
  refRegion: MappingRegionGraph | null,
  targetRegion: MappingRegionGraph | null,
  entryAnchor: string,
): ModelExplorerVisualizerUiState {
  const expandedOf = (region: MappingRegionGraph): string[] => {
    const entry = region.mappingPresentation?.anchors?.[entryAnchor];
    const groups = region.mappingPresentation?.expandedGroups ?? entry?.expandedGroups ?? [];
    return groups.map((id) => `${id}___group___`);
  };
  const paneStates = [];
  const hasBoth =
    !!(refRegion && refRegion.nodes.length > 0) &&
    !!(targetRegion && targetRegion.nodes.length > 0);
  if (refRegion && refRegion.nodes.length > 0) {
    paneStates.push({
      deepestExpandedGroupNodeIds: expandedOf(refRegion),
      selectedNodeId: '',
      selectedGraphId: paneGraphId('reference', refRegion),
      selectedCollectionLabel: REF_COLLECTION_LABEL,
      widthFraction: hasBoth ? 0.5 : 1,
      selected: true,
      flattenLayers: false,
    });
  }
  if (targetRegion && targetRegion.nodes.length > 0) {
    paneStates.push({
      deepestExpandedGroupNodeIds: expandedOf(targetRegion),
      selectedNodeId: '',
      selectedGraphId: paneGraphId('target', targetRegion),
      selectedCollectionLabel: TARGET_COLLECTION_LABEL,
      widthFraction: hasBoth ? 0.5 : 1,
      selected: !hasBoth,
      flattenLayers: false,
    });
  }
  return {
    paneStates,
    layout: hasBoth ? 'columns' : 'single',
    baselinePaneIndex: 0,
  };
}

/**
 * Translates active tensor pairs into Model Explorer Sync Navigation Mapping v2
 * so Model Explorer natively draws filled/hollow tensor glyphs, cross-pane
 * tensor sync, and op-node diff states (`A`, `D`, `T`, modified amber dots).
 */
export function buildSyncNavigationV2(
  refRegion: MappingRegionGraph | null,
  targetRegion: MappingRegionGraph | null,
  pairs: MappingPair[],
): ModelExplorerSyncNavigationData | undefined {
  if (!refRegion || !targetRegion || !refRegion.nodes.length || !targetRegion.nodes.length) {
    return undefined;
  }
  const refGraphId = paneGraphId('reference', refRegion);
  const targetGraphId = paneGraphId('target', targetRegion);
  const entries: ModelExplorerSyncNavigationEntryV2[] = [];
  const seenNodePairs = new Set<string>();

  for (const pair of pairs) {
    const origin = pair.origin === 'manual' ? 'manual' : 'converter';
    // Port-level tensor correspondence (drives native tensor badge glyphs & port sync).
    entries.push({
      from: [
        {
          collection: REF_COLLECTION_LABEL,
          graphId: refGraphId,
          nodeId: pair.reference.node,
          outputId: pair.reference.port,
        },
      ],
      to: [
        {
          collection: TARGET_COLLECTION_LABEL,
          graphId: targetGraphId,
          nodeId: pair.target.node,
          outputId: pair.target.port,
        },
      ],
      direction: 'both',
      origin,
      ...(pair.semanticLabel ? {label: pair.semanticLabel} : {}),
    });

    // Op-level correspondence (drives native op-node diff markers & rollup capsules).
    const nodeKey = `${pair.reference.node}\0${pair.target.node}`;
    if (!seenNodePairs.has(nodeKey)) {
      seenNodePairs.add(nodeKey);
      entries.push({
        from: [
          {
            collection: REF_COLLECTION_LABEL,
            graphId: refGraphId,
            nodeId: pair.reference.node,
          },
        ],
        to: [
          {
            collection: TARGET_COLLECTION_LABEL,
            graphId: targetGraphId,
            nodeId: pair.target.node,
          },
        ],
        direction: 'both',
        origin,
      });
    }
  }

  return {
    type: 'sync_navigation',
    version: 2,
    showDiffHighlights: true,
    mappings: [
      {
        source: {
          collection: REF_COLLECTION_LABEL,
          graphId: refGraphId,
          label: refRegion.runtime || 'Reference',
        },
        target: {
          collection: TARGET_COLLECTION_LABEL,
          graphId: targetGraphId,
          label: targetRegion.runtime || 'Target',
        },
        entries,
      },
    ],
  };
}

/**
 * Translates debugger server metrics, pairing state, and draft-selection state
 * into native Model Explorer `TensorDecoration[]` for one pane.
 */
export function buildTensorDecorations(input: {
  side: MappingSide;
  region: MappingRegionGraph | null;
  refRegion: MappingRegionGraph | null;
  targetRegion: MappingRegionGraph | null;
  pairs: MappingPair[];
  selected: MappingSelection;
  draftSide: MappingSide | null;
  model: GraphArchModel | undefined;
  candidateColor?: string;
  candidateBgColor?: string;
  selectedColor?: string;
}): ModelExplorerTensorDecoration[] {
  const {
    side,
    region,
    refRegion,
    targetRegion,
    pairs,
    selected,
    draftSide,
    model,
    candidateColor = '#1a73e8',
    candidateBgColor = '#e8f0fe',
    selectedColor = '#1a73e8',
  } = input;
  if (!region || !region.nodes.length) {
    return [];
  }

  const otherSide: MappingSide = side === 'reference' ? 'target' : 'reference';
  const candidateSide: MappingSide | null = draftSide
    ? draftSide === 'reference'
      ? 'target'
      : 'reference'
    : null;
  const decorations: ModelExplorerTensorDecoration[] = [];

  for (const node of region.nodes) {
    for (const port of node.outputsMetadata ?? []) {
      const tensor = parseMappingTensor(region, node, port);
      const pair = pairs.find((p) => p[side].id === tensor.id) ?? null;
      const metric = resolvePairMetric(pair, refRegion, targetRegion, model);
      const isSelected = selected[side]?.id === tensor.id;
      const isCandidate = candidateSide === side && !tensor.boundary;
      const isCurrentMatch =
        isCandidate &&
        !!selected[otherSide] &&
        pairs.some((p) => p[otherSide].id === selected[otherSide]!.id && p[side].id === tensor.id);
      const isSubdued = !!draftSide && candidateSide !== side && !isSelected;

      const dec: ModelExplorerTensorDecoration = {
        tensor: {graphId: paneGraphId(side, region), nodeId: node.id, outputId: port.id},
        glyphVariant: pair ? 'filled' : 'hollow',
        tooltip: `${tensor.displayLabel} · ${tensor.dtype} [${tensor.shape.join(', ')}]\n${tensor.name}${metric.label ? `\n${metric.label}` : ''}`,
      };

      if (tensor.boundary) {
        dec.disabled = true;
        dec.statusText = 'Outside range';
      } else if (isCandidate) {
        dec.outlineStyle = 'dashed';
        dec.outlineColor = candidateColor;
        dec.badgeBgColor = candidateBgColor;
        dec.badgeTextColor = candidateColor;
        if (isCurrentMatch) {
          dec.statusText = 'Current match';
        } else {
          dec.actionIcon = 'link';
        }
      } else if (metric.state === 'ready') {
        dec.badgeText = metric.text;
        if (metric.bg) {
          dec.badgeBgColor = metric.bg;
        }
        if (metric.fg) {
          dec.badgeTextColor = metric.fg;
        }
      } else if (metric.state === 'missing') {
        dec.badgeText = '-';
        dec.statusText = 'No value';
      } else if (metric.state === 'unobserved') {
        dec.outlineStyle = 'solid';
        dec.edgeStyle = 'dashed';
        dec.statusText = 'Not observed';
      } else if (metric.state === 'unobservable') {
        dec.dimmed = true;
        dec.edgeStyle = 'dashed';
        dec.statusText = 'Not observable';
      } else {
        dec.edgeStyle = 'dashed';
        dec.statusText = 'Unpaired';
      }

      if (isSelected) {
        dec.edgeHighlight = true;
        dec.edgeHighlightColor = selectedColor;
        dec.outlineStyle = 'solid';
        dec.outlineColor = selectedColor;
      } else if (isSubdued) {
        dec.dimmed = true;
      }

      decorations.push(dec);
    }
  }
  return decorations;
}
