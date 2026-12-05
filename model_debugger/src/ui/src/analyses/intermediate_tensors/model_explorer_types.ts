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
 * TypeScript contract for the upstream `<model-explorer-visualizer>` Custom
 * Element (mirrors `custom_element/index.d.ts` from Model Explorer without
 * pulling in internal or Angular-coupled imports).
 */

import type {ExecutionGraphNode} from '../../server/contracts/artifacts';

/** Canonical reference to one output tensor in a Model Explorer graph. */
export interface ModelExplorerTensorRef {
  graphId: string;
  nodeId: string;
  outputId: string;
}

/** Visual styling and metadata overlay applied to an edge tensor badge. */
export interface ModelExplorerTensorDecoration {
  tensor: ModelExplorerTensorRef;
  badgeText?: string;
  badgeBgColor?: string;
  badgeTextColor?: string;
  glyphVariant?: 'hollow' | 'filled';
  outlineStyle?: 'none' | 'solid' | 'dashed';
  outlineColor?: string;
  dimmed?: boolean;
  disabled?: boolean;
  edgeHighlight?: boolean;
  edgeHighlightColor?: string;
  edgeStyle?: 'solid' | 'dashed';
  tooltip?: string;
  statusText?: string;
  actionIcon?: string;
}

/** Interaction surface that originated a user tensor selection event. */
export type ModelExplorerTensorEventSource = 'badge' | 'picker' | 'terminal';

/** Event payload emitted when a user selects a tensor via badge, picker, or stub. */
export interface ModelExplorerTensorEventDetail {
  tensor: ModelExplorerTensorRef;
  paneIndex: number;
  source: ModelExplorerTensorEventSource;
  bundleSize: number;
}

/** Event payload emitted when pointer hover enters or leaves a tensor badge. */
export interface ModelExplorerTensorHoveredDetail {
  paneIndex: number;
  tensor: ModelExplorerTensorRef | null;
}

/** Event payload emitted when the user dismisses active selection. */
export interface ModelExplorerSelectionDismissedDetail {
  paneIndex: number;
  trigger: 'background' | 'escape';
}

/** Node or output-tensor endpoint inside a Mapping v2 correspondence entry. */
export interface ModelExplorerSyncNavigationEndpoint {
  collection?: string;
  graphId?: string;
  nodeId: string;
  outputId?: string;
}

/** Graph/collection side binding for a Mapping v2 block. */
export interface ModelExplorerSyncNavigationSide {
  collection?: string;
  graphId?: string;
  label?: string;
}

/** Semantic diff classification override for a Mapping v2 entry. */
export type ModelExplorerSyncNavigationMappingKind =
  | 'identical'
  | 'modified'
  | 'transformed'
  | 'fused'
  | 'split';

/** Provenance of a Mapping v2 correspondence entry. */
export type ModelExplorerSyncNavigationMappingOrigin =
  | 'manual'
  | 'converter'
  | 'node_id'
  | 'heuristic';

/** Single correspondence entry between `from` and `to` endpoints in Mapping v2. */
export interface ModelExplorerSyncNavigationEntryV2 {
  from: ModelExplorerSyncNavigationEndpoint[];
  to: ModelExplorerSyncNavigationEndpoint[];
  direction?: 'both' | 'forward';
  kind?: ModelExplorerSyncNavigationMappingKind;
  origin?: ModelExplorerSyncNavigationMappingOrigin;
  label?: string;
}

/** Mapping v2 block binding source and target sides to correspondence entries. */
export interface ModelExplorerSyncNavigationGraphMapping {
  source?: ModelExplorerSyncNavigationSide;
  target?: ModelExplorerSyncNavigationSide;
  entries: ModelExplorerSyncNavigationEntryV2[];
}

/** Sync Navigation configuration payload passed via `VisualizerConfig`. */
export interface ModelExplorerSyncNavigationData {
  type: 'sync_navigation';
  version?: 2;
  disableMappingFallback?: boolean;
  showDiffHighlights?: boolean;
  mappings?: ModelExplorerSyncNavigationGraphMapping[];
}

/** Single graph inside a Model Explorer `GraphCollection`. */
export interface ModelExplorerGraph {
  id: string;
  nodes: ExecutionGraphNode[];
}

/** Named collection of graphs passed to `graphCollections`. */
export interface ModelExplorerGraphCollection {
  label: string;
  graphs: ModelExplorerGraph[];
}

/** Per-pane initial layout and expansion state for `VisualizerUiState`. */
export interface ModelExplorerPaneState {
  deepestExpandedGroupNodeIds: string[];
  selectedNodeId: string;
  selectedGraphId: string;
  selectedCollectionLabel: string;
  widthFraction: number;
  selected?: boolean;
  flattenLayers?: boolean;
}

/** Multi-pane UI state passed to `initialUiState`. */
export interface ModelExplorerVisualizerUiState {
  paneStates: ModelExplorerPaneState[];
  layout?: 'single' | 'columns' | 'grid';
  baselinePaneIndex?: number;
}

/** Visualizer configuration options passed to `<model-explorer-visualizer>`. */
export interface ModelExplorerVisualizerConfig {
  hideTitleBar?: boolean;
  hideToolBar?: boolean;
  hideInfoPanel?: boolean;
  hideLegends?: boolean;
  showSidePanelOnNodeSelection?: boolean;
  keepLayersWithASingleChild?: boolean;
  syncNavigationData?: ModelExplorerSyncNavigationData;
  viewOnNodeConfig?: {
    hideLayerNodeChildrenCount?: boolean;
    hideLayerNodeDescendantsCount?: boolean;
  };
}

/** DOM element interface for `<model-explorer-visualizer>` Custom Element. */
export interface ModelExplorerVisualizerElement extends HTMLElement {
  graphCollections?: ModelExplorerGraphCollection[];
  config?: ModelExplorerVisualizerConfig;
  initialUiState?: ModelExplorerVisualizerUiState;
  theme?: 'light' | 'dark';
  refreshTheme?: () => void;
  fitPaneGraph?: (paneIndex?: number, options?: {duration?: number}) => boolean;
  setPaneBackground?: (color: string | null, paneIndex?: number) => boolean;
  setTensorDecorations?: (decorations: ModelExplorerTensorDecoration[], paneIndex?: number) => void;
  setSelectedTensor?: (tensor: ModelExplorerTensorRef | null, paneIndex?: number) => boolean;
}
