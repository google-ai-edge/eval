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

import {
  Component,
  DestroyRef,
  ElementRef,
  computed,
  effect,
  inject,
  input,
  output,
  signal,
  viewChild,
} from '@angular/core';
import type {ExecutionGraphCollection} from '../../server/contracts/artifacts';
import type {GraphArchBinding, GraphArchModel, GraphSide} from './graph_arch_data';
import {MappingGraphView} from './mapping_graph_view';
import {
  sliceExecutionGraphRegion,
  type ExecutionGraphInput,
  type MappingContext,
  type MappingRegionGraph,
} from './mapping_model';

export interface GraphArchContext {
  stage: string;
  metricId?: string;
  metricName?: string;
  position?: number | null;
  legend?: boolean;
  summary: 'min' | 'max';
  /** Each layer's output at the position, as the server compared it; null where it has none. */
  layers: (number | null)[];
  colors: Record<string, {bgColor: string; textColor: string}>;
  formatted: Record<string, string>;
  /** The model the Graph Diff draws: its skeleton, its anchors' tags and bindings, its points'
   *  tags, all the server's (graph_arch_data). */
  model?: GraphArchModel;
}
/** The Graph Diff's ask for one side's execution graph of a signature. */
export interface GraphRequest {
  side: GraphSide;
  signature: string;
}
/** The answer to a GraphRequest: the server's graph collection, or why there is none. */
export interface GraphDelivery extends GraphRequest {
  artifact: string;
  collection?: ExecutionGraphCollection;
  error?: string;
}
/** One side's tensor of a pair the editor asks the server to save: an operator output of the
 *  signature's graph it shows. */
export interface GraphPairTensor {
  signature: string;
  node: string;
  output: string;
}
/** A pair made by hand in the Mapping pane, for the server to save. */
export interface GraphPairSave {
  ref: GraphPairTensor;
  target: GraphPairTensor;
}
export interface GraphArchSection {
  label: string;
  tensorItems?: {label: string; children: {label: string; value: string}[]}[];
  items: {label: string; value: string; metricBg?: string; shape?: string; selected?: boolean}[];
}
export interface GraphTensorPair {
  referenceId: string;
  targetId: string;
  reference: string;
  target: string;
  referenceName: string;
  targetName: string;
  referenceSource?: string;
  targetSource?: string;
  referenceShape?: string;
  targetShape?: string;
  /** The server's id of a pair made by hand; absent for one the server makes itself. */
  manualId?: string;
  selected: boolean;
  metric?: {
    state: 'unpaired' | 'missing' | 'pending' | 'ready';
    text: string;
    label: string;
    bg?: string;
    fg?: string;
  };
}
export interface GraphMappingView {
  active: boolean;
  editing: boolean;
  canResetDefaults?: boolean;
  title: string;
  anchor: string;
  outputs: {id: string; label: string}[];
  pairs?: GraphTensorPair[];
  draft?: {
    reference: string;
    target: string;
    ready: boolean;
    conflicts: number;
    existing: boolean;
  } | null;
}

const EMPTY_MAPPING_VIEW: GraphMappingView = {
  active: false,
  editing: false,
  title: '',
  anchor: '',
  outputs: [],
};

interface DeliveredSideGraph {
  graph?: ExecutionGraphInput;
  error?: string;
}

/**
 * The Graph Diff host: shows the Layer List and Layer Arch in a same-origin
 * frame, and mounts the native Angular `MappingGraphView` (backed by a single
 * 2-pane `<model-explorer-visualizer>`) directly in the DOM when inspecting a
 * block's execution graph.
 */
@Component({
  selector: 'intermediate-graph-arch',
  imports: [MappingGraphView],
  template: `
    <iframe
      #frame
      title="Graph Diff architecture"
      src="graph-arch-preview/index.html?v=160"
      [hidden]="!!activeMapping()"
      (load)="sync()"
    ></iframe>
    @if (activeMapping(); as mappingCtx) {
      <mapping-graph-view
        #mappingView
        [context]="mappingCtx"
        [model]="context().model"
        [refRegion]="refRegion()"
        [targetRegion]="targetRegion()"
        [legend]="context().legend !== false"
        [loading]="mappingLoading()"
        [error]="mappingError()"
        (closeMapping)="closeMapping()"
        (pairSave)="pairSave.emit($event)"
        (pairDelete)="pairDelete.emit($event)"
        (mappingChange)="mapping.set($event)"
        (selectionChange)="selection.emit($event)"
      />
    }
  `,
  styles: [
    `
      :host {
        display: block;
        min-height: 480px;
        height: 100%;
      }
      iframe {
        display: block;
        width: 100%;
        height: 100%;
        border: 0;
        background: var(--chart-canvas);
      }
    `,
  ],
})
export class IntermediateGraphArch {
  readonly context = input.required<GraphArchContext>();
  readonly selection = output<GraphArchSection[]>();
  readonly graphRequest = output<GraphRequest>();
  /** A pair made by hand, to save; and pairs made by hand, by id, to delete. */
  readonly pairSave = output<GraphPairSave>();
  readonly pairDelete = output<string[]>();
  readonly mapping = signal<GraphMappingView>(EMPTY_MAPPING_VIEW);

  readonly activeMapping = signal<MappingContext | null>(null);
  private readonly deliveredGraphs = signal<Record<string, DeliveredSideGraph>>({});
  private readonly requestedKeys = new Set<string>();

  private readonly frame = viewChild<ElementRef<HTMLIFrameElement>>('frame');
  private readonly mappingView = viewChild<MappingGraphView>('mappingView');
  private readonly channel = 'intermediate-graph-arch';

  private sideDelivery(side: GraphSide): DeliveredSideGraph | undefined {
    const signature = this.context().model?.signatures?.[side];
    if (!signature) {
      return undefined;
    }
    return this.deliveredGraphs()[`${side}\0${signature}`];
  }

  readonly mappingLoading = computed<boolean>(() => {
    const ctx = this.activeMapping();
    const sigs = this.context().model?.signatures;
    if (!ctx || !sigs) {
      return false;
    }
    const waiting = (side: GraphSide): boolean => !!sigs[side] && !this.sideDelivery(side);
    return waiting('ref') || waiting('target');
  });

  readonly mappingError = computed<string>(() => {
    if (!this.activeMapping()) {
      return '';
    }
    return this.sideDelivery('ref')?.error || this.sideDelivery('target')?.error || '';
  });

  readonly refRegion = computed<MappingRegionGraph | null>(() => this.sliceRegion('ref'));
  readonly targetRegion = computed<MappingRegionGraph | null>(() => this.sliceRegion('target'));

  private sliceRegion(side: GraphSide): MappingRegionGraph | null {
    const ctx = this.activeMapping();
    const model = this.context().model;
    const delivered = this.sideDelivery(side)?.graph;
    if (!ctx || !model || !delivered) {
      return null;
    }
    const scope = model.scopes?.[side]?.[ctx.layer];
    const bindingsAtLayer = model.bindings?.[side]?.[ctx.layer] ?? {};
    const anchors: Record<string, GraphArchBinding> = {};
    for (const [id, binding] of Object.entries(bindingsAtLayer)) {
      anchors[id] = binding;
    }
    const block = model.blocks?.[side]?.[ctx.layer]?.[ctx.block];
    const endBinding = block && block.to ? (bindingsAtLayer[block.to] ?? null) : null;
    return sliceExecutionGraphRegion({
      graph: delivered,
      layer: ctx.layer,
      blockName: ctx.block,
      scope,
      anchors,
      entryAnchor: ctx.anchor,
      block,
      endBinding,
    });
  }

  openMapping(ctx: MappingContext): void {
    this.activeMapping.set(ctx);
    this.requestMissingGraphs();
  }

  closeMapping(): void {
    this.activeMapping.set(null);
    this.mapping.set(EMPTY_MAPPING_VIEW);
  }

  mappingAction(
    action: 'back' | 'edit' | 'output' | 'confirm' | 'cancel' | 'reset-default',
    _anchor?: string,
  ): void {
    const view = this.mappingView();
    if (!this.activeMapping() || !view) {
      return;
    }
    if (action === 'back') {
      this.closeMapping();
    } else if (action === 'confirm') {
      view.confirmDraft();
    } else if (action === 'cancel') {
      view.cancelDraft();
    } else if (action === 'reset-default') {
      view.resetDefaults();
    }
  }

  /** Hands the host an execution graph it asked for. */
  deliverGraph(delivery: GraphDelivery): void {
    const key = `${delivery.side}\0${delivery.signature}`;
    if (delivery.error || !delivery.collection?.graphs?.[0]) {
      this.requestedKeys.delete(key);
      this.deliveredGraphs.update((map) => ({
        ...map,
        [key]: {error: delivery.error || 'The server sent no graph'},
      }));
      return;
    }
    const graph = delivery.collection.graphs[0];
    this.deliveredGraphs.update((map) => ({
      ...map,
      [key]: {
        graph: {
          id: `${delivery.artifact}::${delivery.signature}`,
          signature: delivery.signature,
          runtime: delivery.collection!.label,
          sourceGraph: delivery.collection!.label,
          nodes: graph.nodes,
        },
      },
    }));
  }

  resetView(): void {
    if (this.activeMapping()) {
      this.mappingView()?.resetView();
      return;
    }
    this.frame()?.nativeElement.contentWindow?.postMessage(
      {channel: this.channel, type: 'reset-view'},
      location.origin,
    );
  }

  private requestMissingGraphs(): void {
    const sigs = this.context().model?.signatures;
    if (!sigs) {
      return;
    }
    for (const side of ['ref', 'target'] as const) {
      const signature = sigs[side];
      if (!signature) {
        continue;
      }
      const key = `${side}\0${signature}`;
      if (!this.deliveredGraphs()[key] && !this.requestedKeys.has(key)) {
        this.requestedKeys.add(key);
        this.graphRequest.emit({side, signature});
      }
    }
  }

  private surfaceColor(variable: string): string {
    const frame = this.frame()?.nativeElement;
    if (!frame?.parentElement) {
      return '';
    }
    const probe = document.createElement('span');
    probe.style.cssText = `position:absolute;visibility:hidden;pointer-events:none;background:var(${variable})`;
    frame.parentElement.append(probe);
    const color = getComputedStyle(probe).backgroundColor;
    probe.remove();
    return color;
  }

  sync(): void {
    const frame = this.frame()?.nativeElement;
    if (!frame?.contentWindow) {
      return;
    }
    const styles = getComputedStyle(frame);
    frame.contentWindow.postMessage(
      {
        channel: this.channel,
        type: 'context',
        ...this.context(),
        theme: document.documentElement.dataset['theme'] ?? 'light',
        palette: {
          reference: this.surfaceColor('--chart-reference-surface'),
          target: this.surfaceColor('--chart-target-surface'),
          scrollThumb: styles.getPropertyValue('--me-outline-color').trim(),
          canvas: styles.getPropertyValue('--chart-canvas').trim(),
          list: styles.getPropertyValue('--me-surface-container-low-color').trim(),
          low: styles.getPropertyValue('--heat-low').trim(),
          high: styles.getPropertyValue('--heat-high').trim(),
        },
      },
      location.origin,
    );
  }

  constructor() {
    effect(() => {
      this.context();
      this.sync();
      if (this.activeMapping()) {
        this.requestMissingGraphs();
      }
    });

    const receive = (event: MessageEvent): void => {
      if (
        event.origin !== location.origin ||
        event.source !== this.frame()?.nativeElement.contentWindow ||
        event.data?.channel !== this.channel
      ) {
        return;
      }
      if (event.data.type === 'ready') {
        this.closeMapping();
        this.sync();
        return;
      }
      if (event.data.type === 'open-mapping' && event.data.context) {
        const raw = event.data.context as Record<string, unknown>;
        const layer = Number(raw['layer']);
        if (!Number.isFinite(layer)) {
          return;
        }
        this.openMapping({
          layer,
          block: String(raw['block'] ?? '').slice(0, 200),
          anchor: String(raw['anchor'] ?? '').slice(0, 200),
          label: String(raw['label'] ?? '').slice(0, 200),
          title: String(raw['title'] ?? '').slice(0, 400),
          stage: String(raw['stage'] ?? this.context().stage).slice(0, 40),
        });
        return;
      }
      if (event.data.type !== 'selection' || !Array.isArray(event.data.sections)) {
        return;
      }
      if (this.activeMapping()) {
        return;
      }
      const sections: GraphArchSection[] = event.data.sections
        .slice(0, 12)
        .filter(
          (section: GraphArchSection) =>
            typeof section?.label === 'string' && Array.isArray(section.items),
        )
        .map((section: GraphArchSection) => ({
          label: section.label.slice(0, 100),
          tensorItems: Array.isArray(section.tensorItems)
            ? section.tensorItems
                .filter((item) => typeof item?.label === 'string' && Array.isArray(item.children))
                .map((item) => ({
                  label: item.label.slice(0, 300),
                  children: item.children
                    .filter(
                      (child) =>
                        typeof child?.label === 'string' && typeof child.value === 'string',
                    )
                    .map((child) => ({
                      label: child.label.slice(0, 200),
                      value: child.value.slice(0, 4000),
                    })),
                }))
            : undefined,
          items: section.items
            .slice(0, 100)
            .filter((item) => typeof item?.label === 'string' && typeof item.value === 'string')
            .map((item) => ({
              label: item.label.slice(0, 200),
              value: item.value.slice(0, 4000),
              shape: typeof item.shape === 'string' ? item.shape.slice(0, 2000) : undefined,
              metricBg: typeof item.metricBg === 'string' ? item.metricBg.slice(0, 500) : undefined,
              selected: item.selected === true,
            })),
        }));
      this.selection.emit(sections);
    };
    window.addEventListener('message', receive);
    const theme = new MutationObserver(() => this.sync());
    theme.observe(document.documentElement, {attributes: true, attributeFilter: ['data-theme']});
    inject(DestroyRef).onDestroy(() => {
      window.removeEventListener('message', receive);
      theme.disconnect();
    });
  }
}
