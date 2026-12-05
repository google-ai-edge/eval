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
import {MatIconModule} from '@angular/material/icon';
import type {GraphArchModel} from './graph_arch_data';
import type {GraphArchSection, GraphMappingView, GraphPairSave} from './intermediate_graph_arch';
import {
  buildInitialUiState,
  buildMappingDetailsSections,
  buildMappingMetricRows,
  buildModelExplorerCollections,
  buildSyncNavigationV2,
  buildTensorDecorations,
  collectManualMappingPairs,
  computeDraftPairInfo,
  parseMappingTensor,
  resolveAutomaticPairs,
  type MappingContext,
  type MappingPair,
  type MappingRegionGraph,
  type MappingSelection,
  type MappingSide,
  type MappingTensor,
} from './mapping_model';
import {ensureModelExplorerDefined} from './model_explorer_loader';
import type {
  ModelExplorerSelectionDismissedDetail,
  ModelExplorerTensorEventDetail,
  ModelExplorerVisualizerElement,
} from './model_explorer_types';

/**
 * Angular host for the execution-graph Tensor Mapping view.
 *
 * Mounts a single Shadow-DOM-isolated 2-pane `<model-explorer-visualizer>`
 * directly in the DOM (zero nested iframes) and delegates edge tensor badges,
 * `#tensor-picker`, cross-pane port sync, and op-node diff markers to Model
 * Explorer's native v2 Custom Element API.
 */
@Component({
  selector: 'mapping-graph-view',
  imports: [MatIconModule],
  template: `
    <div class="mapping-canvas">
      <div #host class="mapping-host"></div>
      <button
        type="button"
        class="mapping-close"
        aria-label="Close Mapping and return to Arch"
        title="Close Mapping · Return to Arch"
        (click)="closeMapping.emit()"
      >
        <mat-icon>close</mat-icon>
      </button>
      @if (statusMessage(); as status) {
        <div
          class="mapping-status"
          [class.mapping-error]="!!error() || !!loadError()"
          role="status"
        >
          {{ status }}
        </div>
      }
    </div>
  `,
  styleUrl: './mapping_graph_view.scss',
})
export class MappingGraphView {
  readonly context = input.required<MappingContext>();
  readonly model = input<GraphArchModel | undefined>(undefined);
  readonly refRegion = input<MappingRegionGraph | null>(null);
  readonly targetRegion = input<MappingRegionGraph | null>(null);
  readonly legend = input<boolean>(true);
  readonly loading = input<boolean>(false);
  readonly error = input<string>('');

  readonly closeMapping = output<void>();
  readonly pairSave = output<GraphPairSave>();
  readonly pairDelete = output<string[]>();
  readonly mappingChange = output<GraphMappingView>();
  readonly selectionChange = output<GraphArchSection[]>();

  readonly draftSide = signal<MappingSide | null>(null);
  readonly selected = signal<MappingSelection>({reference: null, target: null});
  readonly loadError = signal<string>('');
  private readonly visualizerReady = signal<boolean>(false);
  private readonly themeMode = signal<'light' | 'dark'>(readDocumentTheme());
  private readonly host = viewChild<ElementRef<HTMLDivElement>>('host');

  private element: ModelExplorerVisualizerElement | null = null;
  private mountGeneration = 0;

  readonly automaticPairs = computed<MappingPair[]>(() =>
    resolveAutomaticPairs(
      this.refRegion(),
      this.targetRegion(),
      this.context().anchor,
      this.model()?.pointPairs ?? {},
    ),
  );

  readonly manualPairs = computed<MappingPair[]>(() =>
    collectManualMappingPairs(
      this.refRegion(),
      this.targetRegion(),
      this.model()?.manualPairs ?? [],
    ),
  );

  readonly allPairs = computed<MappingPair[]>(() => [
    ...this.automaticPairs(),
    ...this.manualPairs(),
  ]);

  readonly canResetDefaults = computed<boolean>(() => this.manualPairs().length > 0);

  readonly draftInfo = computed(() =>
    computeDraftPairInfo(this.draftSide(), this.selected(), this.allPairs()),
  );

  readonly mappingView = computed<GraphMappingView>(() => {
    const ctx = this.context();
    const notes = [
      ...new Set(
        [this.refRegion(), this.targetRegion()]
          .map((g) => g?.mappingPresentation?.note)
          .filter((n): n is string => !!n),
      ),
    ];
    return {
      active: true,
      editing: false,
      canResetDefaults: this.canResetDefaults(),
      title: [ctx.title, ...notes].filter(Boolean).join(' · '),
      anchor: ctx.anchor,
      draft: this.draftInfo(),
      pairs: buildMappingMetricRows({
        refGraph: this.refRegion(),
        targetGraph: this.targetRegion(),
        pairs: this.allPairs(),
        selected: this.selected(),
        model: this.model(),
      }),
      outputs: [],
    };
  });

  readonly detailsSections = computed<GraphArchSection[]>(() =>
    buildMappingDetailsSections({
      context: this.context(),
      refGraph: this.refRegion(),
      targetGraph: this.targetRegion(),
      pairs: this.allPairs(),
      provenance: this.model()?.provenance ?? '',
    }),
  );

  readonly statusMessage = computed<string>(() => {
    if (this.error()) {
      return this.error();
    }
    if (this.loadError()) {
      return this.loadError();
    }
    if (this.loading()) {
      return 'Loading execution graphs…';
    }
    const refNodes = this.refRegion()?.nodes.length ?? 0;
    const targetNodes = this.targetRegion()?.nodes.length ?? 0;
    if (refNodes === 0 && targetNodes === 0) {
      return (
        this.refRegion()?.mappingPresentation?.note ||
        this.targetRegion()?.mappingPresentation?.note ||
        'No execution graph selected'
      );
    }
    return this.visualizerReady() ? '' : 'Loading Model Explorer…';
  });

  constructor() {
    // Reset draft selection whenever the active region or context changes.
    effect(() => {
      this.context();
      this.refRegion();
      this.targetRegion();
      this.draftSide.set(null);
      this.selected.set({reference: null, target: null});
    });

    // Emit view & details snapshots whenever derived state updates.
    effect(() => {
      this.mappingChange.emit(this.mappingView());
    });
    effect(() => {
      this.selectionChange.emit(this.detailsSections());
    });

    // Mount / re-mount `<model-explorer-visualizer>` when regions or sync graph change.
    effect(() => {
      const container = this.host()?.nativeElement;
      const ref = this.refRegion();
      const target = this.targetRegion();
      const entryAnchor = this.context().anchor;
      const legend = this.legend();
      const syncData = buildSyncNavigationV2(ref, target, this.allPairs());
      if (!container) {
        return;
      }
      const collections = buildModelExplorerCollections(ref, target);
      if (!collections.length) {
        this.teardownVisualizer(container);
        return;
      }
      void this.mountVisualizer(container, {
        collections,
        initialUiState: buildInitialUiState(ref, target, entryAnchor),
        syncData,
        hideLegends: !legend,
      });
    });

    // Update decorations, selection, theme, and pane backgrounds without remounting.
    effect(() => {
      const ready = this.visualizerReady();
      const el = this.element;
      const theme = this.themeMode();
      const ref = this.refRegion();
      const target = this.targetRegion();
      const pairs = this.allPairs();
      const selected = this.selected();
      const draftSide = this.draftSide();
      const model = this.model();
      if (!ready || !el) {
        return;
      }
      el.theme = theme;
      el.refreshTheme?.();
      this.applyPaneBackgrounds(el, !!ref?.nodes.length, !!target?.nodes.length);
      this.applyDecorations(el, ref, target, pairs, selected, draftSide, model);
    });

    const themeObserver = new MutationObserver(() => {
      this.themeMode.set(readDocumentTheme());
    });
    themeObserver.observe(document.documentElement, {
      attributes: true,
      attributeFilter: ['data-theme'],
    });

    const onKeydown = (ev: KeyboardEvent): void => {
      if (ev.key !== 'Escape') {
        return;
      }
      if (this.draftSide() || this.selected().reference || this.selected().target) {
        ev.preventDefault();
        this.cancelDraft();
      } else {
        ev.preventDefault();
        this.closeMapping.emit();
      }
    };
    document.addEventListener('keydown', onKeydown);

    inject(DestroyRef).onDestroy(() => {
      this.mountGeneration++;
      themeObserver.disconnect();
      document.removeEventListener('keydown', onKeydown);
      this.element = null;
    });
  }

  /** Fits both panes to their graph bounds. */
  resetView(): void {
    if (!this.element || !this.visualizerReady()) {
      return;
    }
    this.element.fitPaneGraph?.(0, {duration: 0});
    this.element.fitPaneGraph?.(1, {duration: 0});
  }

  /** Cancels the current draft selection. */
  cancelDraft(): void {
    this.draftSide.set(null);
    this.selected.set({reference: null, target: null});
    this.element?.setSelectedTensor?.(null, 0);
    this.element?.setSelectedTensor?.(null, 1);
  }

  /** Confirms the current draft pair and emits `pairSave` to the server host. */
  confirmDraft(): void {
    const draft = this.draftInfo();
    if (!draft?.ready) {
      return;
    }
    const {reference, target} = this.selected();
    const refGraph = this.refRegion();
    const targetGraph = this.targetRegion();
    if (!draft.existing && reference && target && refGraph && targetGraph) {
      this.pairSave.emit({
        ref: {signature: refGraph.signature, node: reference.node, output: reference.port},
        target: {signature: targetGraph.signature, node: target.node, output: target.port},
      });
    }
    this.draftSide.set(null);
  }

  /** Emits `pairDelete` for all manual pairs currently visible in this region. */
  resetDefaults(): void {
    const ids = this.manualPairs()
      .map((p) => p.manualId)
      .filter((id): id is string => !!id);
    if (ids.length) {
      this.pairDelete.emit(ids);
    }
    this.cancelDraft();
  }

  private teardownVisualizer(container: HTMLDivElement): void {
    this.mountGeneration++;
    this.visualizerReady.set(false);
    this.element = null;
    container.replaceChildren();
  }

  private async mountVisualizer(
    container: HTMLDivElement,
    options: {
      collections: ReturnType<typeof buildModelExplorerCollections>;
      initialUiState: ReturnType<typeof buildInitialUiState>;
      syncData: ReturnType<typeof buildSyncNavigationV2>;
      hideLegends: boolean;
    },
  ): Promise<void> {
    const generation = ++this.mountGeneration;
    this.visualizerReady.set(false);
    this.loadError.set('');
    this.element = null;
    container.replaceChildren();

    try {
      await ensureModelExplorerDefined();
    } catch (err) {
      if (generation === this.mountGeneration) {
        this.loadError.set(err instanceof Error ? err.message : String(err));
      }
      return;
    }
    if (generation !== this.mountGeneration) {
      return;
    }

    const el = document.createElement(
      'model-explorer-visualizer',
    ) as ModelExplorerVisualizerElement;
    el.style.display = 'block';
    el.style.width = '100%';
    el.style.height = '100%';
    el.theme = this.themeMode();
    el.graphCollections = options.collections;
    el.initialUiState = options.initialUiState;
    el.config = {
      hideTitleBar: true,
      hideToolBar: false,
      hideInfoPanel: true,
      hideLegends: options.hideLegends,
      keepLayersWithASingleChild: true,
      ...(options.syncData ? {syncNavigationData: options.syncData} : {}),
      viewOnNodeConfig: {
        hideLayerNodeChildrenCount: true,
        hideLayerNodeDescendantsCount: true,
      },
    };

    el.addEventListener('modelGraphProcessed', () => {
      if (generation !== this.mountGeneration) {
        return;
      }
      this.visualizerReady.set(true);
      this.applyPaneBackgrounds(
        el,
        !!this.refRegion()?.nodes.length,
        !!this.targetRegion()?.nodes.length,
      );
      this.applyDecorations(
        el,
        this.refRegion(),
        this.targetRegion(),
        this.allPairs(),
        this.selected(),
        this.draftSide(),
        this.model(),
      );
      requestAnimationFrame(() => {
        if (generation !== this.mountGeneration) {
          return;
        }
        el.fitPaneGraph?.(0, {duration: 0});
        el.fitPaneGraph?.(1, {duration: 0});
      });
    });

    el.addEventListener('tensorSelected', (ev: Event) => {
      if (generation !== this.mountGeneration) {
        return;
      }
      const detail = (ev as CustomEvent<ModelExplorerTensorEventDetail>).detail;
      if (detail?.tensor) {
        this.handleTensorSelected(detail);
      }
    });

    el.addEventListener('selectionDismissed', (ev: Event) => {
      if (generation !== this.mountGeneration) {
        return;
      }
      const detail = (ev as CustomEvent<ModelExplorerSelectionDismissedDetail>).detail;
      if (detail) {
        this.cancelDraft();
      }
    });

    this.element = el;
    container.append(el);
  }

  private handleTensorSelected(detail: ModelExplorerTensorEventDetail): void {
    const hasRef = !!this.refRegion()?.nodes.length;
    const side: MappingSide = detail.paneIndex === 0 && hasRef ? 'reference' : 'target';
    const region = side === 'reference' ? this.refRegion() : this.targetRegion();
    if (!region) {
      return;
    }
    const node = region.nodes.find((n) => n.id === detail.tensor.nodeId);
    const port = node?.outputsMetadata?.find((p) => p.id === detail.tensor.outputId);
    if (!node || !port) {
      return;
    }
    const tensor: MappingTensor = parseMappingTensor(region, node, port);
    if (tensor.boundary) {
      return;
    }

    const currentDraft = this.draftSide();
    if (!currentDraft) {
      this.draftSide.set(side);
      this.selected.set(
        side === 'reference'
          ? {reference: tensor, target: null}
          : {reference: null, target: tensor},
      );
      return;
    }
    if (currentDraft === side) {
      if (this.selected()[side]?.id === tensor.id) {
        this.cancelDraft();
        return;
      }
      this.selected.set(
        side === 'reference'
          ? {reference: tensor, target: null}
          : {reference: null, target: tensor},
      );
      return;
    }
    this.selected.update((prev) => ({...prev, [side]: tensor}));
    this.confirmDraft();
  }

  private applyPaneBackgrounds(
    el: ModelExplorerVisualizerElement,
    hasRef: boolean,
    hasTarget: boolean,
  ): void {
    const refBg = resolveSurfaceColor(this.host()?.nativeElement, '--chart-reference-surface');
    const targetBg = resolveSurfaceColor(this.host()?.nativeElement, '--chart-target-surface');
    if (hasRef && refBg) {
      el.setPaneBackground?.(refBg, 0);
    }
    if (hasTarget && targetBg) {
      el.setPaneBackground?.(targetBg, hasRef ? 1 : 0);
    }
  }

  private applyDecorations(
    el: ModelExplorerVisualizerElement,
    ref: MappingRegionGraph | null,
    target: MappingRegionGraph | null,
    pairs: MappingPair[],
    selected: MappingSelection,
    draftSide: MappingSide | null,
    model: GraphArchModel | undefined,
  ): void {
    const hasRef = !!(ref && ref.nodes.length > 0);
    const hasTarget = !!(target && target.nodes.length > 0);
    if (hasRef) {
      el.setTensorDecorations?.(
        buildTensorDecorations({
          side: 'reference',
          region: ref,
          refRegion: ref,
          targetRegion: target,
          pairs,
          selected,
          draftSide,
          model,
        }),
        0,
      );
    }
    if (hasTarget) {
      el.setTensorDecorations?.(
        buildTensorDecorations({
          side: 'target',
          region: target,
          refRegion: ref,
          targetRegion: target,
          pairs,
          selected,
          draftSide,
          model,
        }),
        hasRef ? 1 : 0,
      );
    }
  }
}

function readDocumentTheme(): 'light' | 'dark' {
  return document.documentElement.dataset['theme'] === 'dark' ? 'dark' : 'light';
}

function resolveSurfaceColor(host: HTMLElement | undefined, variable: string): string {
  if (!host?.parentElement) {
    return '';
  }
  const probe = document.createElement('span');
  probe.style.cssText = `position:absolute;visibility:hidden;pointer-events:none;background:var(${variable})`;
  host.parentElement.append(probe);
  const color = getComputedStyle(probe).backgroundColor;
  probe.remove();
  return color;
}
