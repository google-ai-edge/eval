# Copyright 2026 The AI Edge Model Explorer Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Optional on-demand runner build provider interface.

A server runs without a builder by default: users pick from runners already
installed or registered in the manifests directory. When a host environment
supplies a `RunnerBuilder` implementation, the server can validate revision
specs, list suggested revisions, and build requested runners on demand during
Session preparation before launching.
"""

import abc
from collections.abc import Callable
import dataclasses


@dataclasses.dataclass(frozen=True)
class Preset:
  """One buildable runner target offered by a builder.

  Attributes:
      id: Stable machine identifier (e.g. 'android_apk', 'litert_lm').
      runtime: Runtime name displayed in the UI (e.g. 'LiteRT-LM').
      target: Launch target ('local' or 'android').
      label: Human-readable preset label.
      model_mode: How the runner consumes models ('upload' or 'in_place').
  """

  id: str
  runtime: str
  target: str
  label: str
  model_mode: str = 'upload'


@dataclasses.dataclass(frozen=True)
class RevisionOption:
  """One suggested source revision shown in the version selector.

  Attributes:
      id: Revision string accepted by `validate()` and `ensure_built()`.
      label: Human-readable label shown in the UI.
      kind: Category hint ('workspace', 'recent', 'head', 'saved').
  """

  id: str
  label: str
  kind: str = 'saved'


@dataclasses.dataclass(frozen=True)
class ValidationResult:
  """Outcome of pre-checking a `(preset_id, revision)` pair before building.

  Attributes:
      valid: Whether the preset and revision can be built.
      resolved_id: Canonical build id to pass to `launch()` when valid.
      label: Human-readable label for the resolved build.
      message: Human-readable status or error explanation.
  """

  valid: bool
  resolved_id: str = ''
  label: str = ''
  message: str = ''


class RunnerBuilder(abc.ABC):
  """Interface for an optional host-supplied on-demand runner builder."""

  @abc.abstractmethod
  def presets(self) -> list[Preset]:
    """Returns the allowlisted build presets this builder supports."""

  @abc.abstractmethod
  def list_revisions(self, query: str = '') -> list[RevisionOption]:
    """Returns suggested revisions, optionally filtered by `query`."""

  @abc.abstractmethod
  def validate(self, preset_id: str, revision: str) -> ValidationResult:
    """Fast pre-check of `(preset_id, revision)` without running a build."""

  @abc.abstractmethod
  def can_build(self, build_id: str) -> bool:
    """Whether `build_id` should be ensured/refreshed before launching."""

  @abc.abstractmethod
  def ensure_built(
      self,
      build_id: str,
      on_status: Callable[[str], None] | None = None,
  ) -> str:
    """Ensures `build_id` is built and registered; returns the manifest id.

    Args:
        build_id: A build spec accepted by `can_build()`.
        on_status: Optional callback invoked with short progress messages.

    Returns:
        The concrete manifest build id now present in `RunnerBuilds`.

    Raises:
        RuntimeError: The build or validation failed.
    """
