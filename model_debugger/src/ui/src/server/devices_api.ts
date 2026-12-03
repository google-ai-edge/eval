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

import {inject, Injectable} from '@angular/core';
import {ServerClient} from './server_client';
import type {
  DeviceCandidates,
  LocalModelRegistration,
  RunnerBuildCatalog,
  RunnerBuilderInfo,
  RunnerDevice,
  RunnerRevisionOption,
  RunnerValidationResult,
} from './contracts/devices';

/** /api/devices and /api/runners: devices, builds, optional builder, and local model registration. */
@Injectable({providedIn: 'root'})
export class DevicesApi {
  private readonly client = inject(ServerClient);
  devices(): Promise<DeviceCandidates> {
    return this.client.get<DeviceCandidates>('devices');
  }
  inspectDevice(id: string): Promise<Partial<RunnerDevice>> {
    return this.client.post<Partial<RunnerDevice>>('devices/inspect', {id});
  }
  /** The runner versions of a device, read without launching any. */
  deviceBuilds(id: string): Promise<RunnerBuildCatalog> {
    return this.client.get<RunnerBuildCatalog>(`devices/builds?id=${encodeURIComponent(id)}`);
  }
  /** Fetches optional on-demand runner builder metadata and default revisions. */
  runnerBuilder(): Promise<RunnerBuilderInfo> {
    return this.client.get<RunnerBuilderInfo>('runners/builder');
  }
  /** Lists filtered revision suggestions for the runner builder. */
  runnerRevisions(query: string): Promise<{revisions: RunnerRevisionOption[]}> {
    return this.client.get<{revisions: RunnerRevisionOption[]}>(
      `runners/revisions?q=${encodeURIComponent(query)}`,
    );
  }
  /** Pre-checks a `(preset, revision)` pair before launching a session. */
  validateRunnerRevision(options: {
    preset: string;
    revision: string;
  }): Promise<RunnerValidationResult> {
    return this.client.post<RunnerValidationResult>('runners/validate', options);
  }
  /** Dynamically registers a local model directory for an in-place runtime. */
  addLocalModel(options: {path: string; runtime: string}): Promise<LocalModelRegistration> {
    return this.client.post<LocalModelRegistration>('models/local', options);
  }
}
