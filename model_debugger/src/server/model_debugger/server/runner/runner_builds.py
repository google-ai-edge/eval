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

"""The command-line runner builds this computer can launch.

Two kinds:
- a kept build: a directory `<commit>/` of the kept builds' directory
  (DEFAULT_KEPT), which src/runner's `cli:keep` writes: the runner, the six
  LIBRARIES it loads from beside itself, and build.json, which names the
  LiteRT-LM commit, its date and CL, and the SHA-256 of each file; nothing
  else there may be loaded or run;
- the development build: one runner file, by default the one Bazel built
  last in src/runner; its id is DEVELOPMENT.

Listing reads the directories on every call and launches nothing, so a build
kept while the server runs shows up at once. What a build reports is learned
when it runs: its side then checks the commit (session/side.py).
"""

# The classes define a `list` method, which a `list[...]` annotation in the
# class body would name if annotations were evaluated on definition.
from __future__ import annotations

import collections
from collections.abc import Collection, Mapping
import dataclasses
import datetime
import hashlib
import json
import os
import pathlib
import re
import shutil
import threading
from typing import Any
import uuid

from absl import logging

# The id of the development build, as a Session records its choice of it.
DEVELOPMENT = 'dev'
# The id of the PyTorch runner, the one build of PyTorch runs.
PYTORCH = 'pytorch'
# The id of the external runner: a runner of another runtime, which the server
# knows only by the command that runs it and the runtime name it was given
# (RunnerBuilds). Like the PyTorch runner, it reads its model in place.
EXTERNAL = 'external'
# The id of the Runner App already installed on a phone, when choosing builds.
INSTALLED = 'installed'

# Launch targets a build manifest can declare.
TARGET_LOCAL = 'local'
TARGET_ANDROID = 'android'
_VALID_TARGETS = frozenset((TARGET_LOCAL, TARGET_ANDROID))

# How a runner consumes its model: uploaded over gRPC or read in place.
MODEL_MODE_UPLOAD = 'upload'
MODEL_MODE_IN_PLACE = 'in_place'
_VALID_MODEL_MODES = frozenset((MODEL_MODE_UPLOAD, MODEL_MODE_IN_PLACE))

# Prefix of temporary staging directories being removed by collect().
_PENDING_PREFIX = '.pending-'


def external_id(runtime: str) -> str:
  """The build id of an external runner hosting `runtime`."""
  return f'{EXTERNAL}:{runtime}'


def is_external(build_id: str | None) -> bool:
  """Whether `build_id` names an external runner build."""
  return build_id == EXTERNAL or (
      isinstance(build_id, str) and build_id.startswith(f'{EXTERNAL}:')
  )


def is_in_place(build_id: str | None) -> bool:
  """Whether `build_id` reads its model in place (--model_dir)."""
  return build_id == PYTORCH or is_external(build_id)


def is_commit_id(build_id: str | None) -> bool:
  """Whether `build_id` is a 40-hex kept commit SHA."""
  return isinstance(build_id, str) and bool(_COMMIT.fullmatch(build_id))


# The runtimes a build hosts, as the UI names them.
LITERT_LM = 'LiteRT-LM'
PYTORCH_RUNTIME = 'PyTorch'
# Where `cli:keep` keeps the builds of this computer.
DEFAULT_KEPT = (
    pathlib.Path.home()
    / 'Library/Application Support/model_debugger/runners/macos_arm64'
)
# The libraries a kept build's runner loads from beside itself, as
# src/runner's cli/keep.sh keeps them: LiteRT-LM's library, the two it links
# and its two GPU plugins (llm/litert_lm/litert_lm_library.bzl, macos_arm64).
LIBRARIES = (
    'liblitert-lm.dylib',
    'libLiteRt.dylib',
    'libGemmaModelConstraintProvider.dylib',
    'libwebgpu_dawn.dylib',
    'libLiteRtWebGpuAccelerator.dylib',
)
_RUNNER = 'runner'
_BUILD_JSON = 'build.json'
# Where a commit with no date it can be ordered by sorts: after every other.
_UNDATED = datetime.datetime.min.replace(tzinfo=datetime.timezone.utc)
# The library whose LiteRT-LM repository holds the development build's
# commit.json.
_LIBRARY = 'liblitert-lm.dylib'
_COMMIT = re.compile(r'[0-9a-f]{40}')
_SHA256_HEX = re.compile(r'^[0-9a-f]{64}$')
_CHUNK = 1 << 20
_RUNTIME_NAME_LIMIT = 128


def validate_external_runtime(runtime: str) -> str:
  """Normalizes and validates an external runner's runtime name.

  Args:
      runtime: The configured external runtime name.

  Returns:
      The stripped runtime name.

  Raises:
      ValueError: `runtime` is empty/whitespace, exceeds the length limit,
        contains control characters, or names a built-in runtime.
  """
  if not isinstance(runtime, str):
    raise ValueError(
        f'The external runner needs a runtime name of its own, not {runtime!r}.'
    )
  stripped = runtime.strip()
  if (
      not stripped
      or stripped in (LITERT_LM, PYTORCH_RUNTIME)
      or len(stripped) > _RUNTIME_NAME_LIMIT
      or any(ord(char) < 32 for char in stripped)
  ):
    raise ValueError(
        f'The external runner needs a runtime name of its own, not {runtime!r}.'
    )
  return stripped


@dataclasses.dataclass(frozen=True)
class Build:
  """A runner build, as read without launching it.

  Attributes:
      id: The LiteRT-LM commit of a kept build; DEVELOPMENT for the development
        build.
      runner: The command-line runner to run.
      commit: The LiteRT-LM commit it was built against; '' when it is known
        only once it runs.
      commit_date: When that commit was made (ISO 8601), or ''.
      cl: The commit's CL, or ''.
      sha256: The SHA-256 of each file of a kept build, by name, as build.json
        has them; empty for the development build, which is run as it is.
      reason: Why it cannot be launched; '' when it can.
      runtime: The runtime its runner hosts: LITERT_LM, PYTORCH_RUNTIME or the
        external runtime's name.
      command: The command that runs it, if not its runner alone (the PyTorch
        and external runners').
      target: Launch target ('local' or 'android'); defaults to TARGET_LOCAL.
      model_mode: How the runner consumes models ('upload' or 'in_place');
        defaults to MODEL_MODE_UPLOAD.
      custom_label: Explicit display label from a manifest; '' uses the default
        generated label.
      managed: Whether this manifest was produced by a builder and is eligible
        for Session-reference GC via collect().
      manifest_path: Path to the backing `runners.d/*.json` manifest, or None.
      artifact_dir: Directory holding managed build files for GC, or None.
      source_spec: Optional build spec (`preset@rev`) that produced this
        manifest, matched alongside `id` during collect().
  """

  id: str
  runner: pathlib.Path
  commit: str
  commit_date: str
  cl: str
  sha256: dict[str, str]
  reason: str
  runtime: str = LITERT_LM
  command: tuple[str, ...] = ()
  target: str = TARGET_LOCAL
  model_mode: str = MODEL_MODE_UPLOAD
  custom_label: str = ''
  managed: bool = False
  manifest_path: pathlib.Path | None = None
  artifact_dir: pathlib.Path | None = None
  source_spec: str = ''

  @property
  def available(self) -> bool:
    """Whether it can be launched, as far as its files tell."""
    return not self.reason

  @property
  def label(self) -> str:
    """What the user knows it by; unique among the builds listed."""
    if self.custom_label:
      return self.custom_label
    if self.id == PYTORCH:
      return 'PyTorch runner'
    if is_external(self.id):
      return f'{self.runtime} runner'
    if self.id == DEVELOPMENT:
      return 'Development build · ' + (
          f'LiteRT-LM {self.commit[:12]}'
          if self.commit
          else 'commit known at start'
      )
    date = self.commit_date[:10]
    return f'LiteRT-LM {self.id[:12]}' + (f' · {date}' if date else '')


class NotThereError(RuntimeError):
  """No build was chosen, or the one chosen is no longer on this computer.

  Its message says what is wrong and how to bring the build back. Choosing
  another version is the other way out, and how depends on whether the
  Session has run (session/side.py).

  Attributes:
      problem: What is wrong, as a clause.
      fix: How to bring the build back, as a clause; '' when none was chosen.
  """

  def __init__(self, problem: str, fix: str) -> None:
    """Holds what is wrong and how to bring the build back.

    Args:
        problem: What is wrong, as a clause.
        fix: How to bring the build back, as a clause, or ''.
    """
    super().__init__(f'{problem}; {fix}.' if fix else f'{problem}.')
    self.problem = problem
    self.fix = fix


class RunnerBuilds:
  """The kept builds of a directory, and a development build."""

  def __init__(
      self,
      kept: pathlib.Path | None,
      development: pathlib.Path | None,
      pytorch: tuple[str, ...] | None = None,
      pytorch_setup: str = '',
      external: tuple[str, ...] | None = None,
      external_runtime: str = '',
      external_runners: Mapping[str, tuple[str, ...]] | None = None,
      manifests: pathlib.Path | None = None,
  ) -> None:
    """Lists the builds kept in `kept`, `manifests`, and `development`.

    Args:
        kept: The kept builds' directory, or None for none; a missing one keeps
          none.
        development: The development build's runner, or None for none; a missing
          file is none.
        pytorch: The command that runs the PyTorch runner, or None for none.
        pytorch_setup: How to make that command, as a clause, for the reason it
          cannot be launched while it is not there.
        external: The command that runs the external runner, or None for none.
        external_runtime: The name of the runtime it hosts, as the UI shows it
          and models and runs record it; required with `external`.
        external_runners: Additional external runners, keyed by runtime name.
        manifests: Directory of hot-reloaded `*.json` runner manifests, or None.

    Raises:
        ValueError: An external runner comes without a runtime name, or with one
          of the runtimes this server knows itself, or duplicates another.
    """
    self._kept = kept
    self._development = development
    self._pytorch = tuple(pytorch) if pytorch else None
    self._pytorch_setup = pytorch_setup
    self._manifests = manifests
    self._lock = threading.Lock()
    self._using: collections.Counter[str] = collections.Counter()
    self._externals: dict[str, tuple[str, ...]] = {}
    if external:
      runtime_name = validate_external_runtime(external_runtime)
      self._externals[runtime_name] = tuple(external)
    for runtime_name, command in (external_runners or {}).items():
      runtime_name = validate_external_runtime(runtime_name)
      if runtime_name in self._externals:
        raise ValueError(
            f'Duplicate external runner for runtime {runtime_name!r}.'
        )
      if not command:
        raise ValueError(
            f'External runner command for {runtime_name!r} must not be empty.'
        )
      self._externals[runtime_name] = tuple(command)

  @property
  def external_runtime(self) -> str:
    """The first external runner's runtime name; '' when there is none."""
    return next(iter(self._externals), '')

  @property
  def external_runtimes(self) -> tuple[str, ...]:
    """Every registered external runner's runtime name."""
    return tuple(self._externals)

  @property
  def kept_directory(self) -> pathlib.Path | None:
    """The kept builds' directory, as given."""
    return self._kept

  @property
  def manifests_directory(self) -> pathlib.Path | None:
    """The hot-reloaded manifest directory (`runners.d/`), as given."""
    return self._manifests

  def hold(self, build_id: str | None) -> None:
    """Marks `build_id` in use so `collect()` will not remove it."""
    if not build_id:
      return
    with self._lock:
      self._using[build_id] += 1

  def release(self, build_id: str | None) -> None:
    """Releases a prior `hold()` on `build_id`."""
    if not build_id:
      return
    with self._lock:
      if self._using[build_id] > 1:
        self._using[build_id] -= 1
      else:
        self._using.pop(build_id, None)

  def collect(self, used: Collection[str]) -> list[str]:
    """Deletes managed manifest builds no Session or active launch uses.

    Mirrors `model_store.ModelStore.collect()` and `PreparedModels.collect()`:
    unmanaged (user-supplied) manifests are never deleted; managed artifacts
    are first unlinked from `manifests` and renamed to `.pending-<uuid>` under
    the lock, then removed outside the lock.

    Args:
        used: Build ids referenced by existing Sessions.

    Returns:
        The build ids deleted.
    """
    if self._manifests is None or not self._manifests.is_dir():
      return []
    managed_root = self._manifests.parent.resolve()
    used_set = set(used)
    trash: list[tuple[str, pathlib.Path | None]] = []
    pending_roots: set[pathlib.Path] = set()
    with self._lock:
      active = used_set | set(self._using)
      for path in sorted(self._manifests.iterdir()):
        if not _is_manifest_file(path):
          continue
        build = _manifest_build(path)
        if not build.managed:
          continue
        safe_dir = (
            build.artifact_dir
            if build.artifact_dir is not None
            and _safe_managed_dir(build.artifact_dir, managed_root)
            else None
        )
        if safe_dir is not None and safe_dir.parent.is_dir():
          pending_roots.add(safe_dir.parent)
        if build.id in active or (
            build.source_spec and build.source_spec in active
        ):
          continue
        gone: pathlib.Path | None = None
        if safe_dir is not None and safe_dir.is_dir():
          candidate = safe_dir.parent / (_PENDING_PREFIX + uuid.uuid4().hex)
          try:
            safe_dir.rename(candidate)
            gone = candidate
          except OSError:
            continue
        path.unlink(missing_ok=True)
        trash.append((build.id, gone))
      just_renamed = {gone for _, gone in trash if gone is not None}
      # Sweep any leftover .pending-* staging dirs from an earlier crash.
      for root in pending_roots:
        for entry in sorted(root.iterdir()):
          if (
              entry not in just_renamed
              and entry.name.startswith(_PENDING_PREFIX)
              and not entry.is_symlink()
              and entry.is_dir()
          ):
            trash.append(('', entry))
    for build_id, gone in trash:
      if build_id:
        logging.info(
            'Deleting managed runner build %s: no Session uses it', build_id
        )
      if gone is not None:
        shutil.rmtree(gone, ignore_errors=True)
    return [build_id for build_id, _ in trash if build_id]

  def list(self, target: str | None = None) -> list[Build]:
    """Returns every build: kept ones, manifests, dev, PyTorch, external."""
    builds = []
    if self._kept is not None and self._kept.is_dir():
      builds = [
          _kept_build(directory)
          for directory in self._kept.iterdir()
          if directory.is_dir() and _COMMIT.fullmatch(directory.name)
      ]
      builds.sort(key=lambda build: build.id)
      builds.sort(
          key=lambda build: _commit_time(build.commit_date),
          reverse=True,
      )
    if self._manifests is not None and self._manifests.is_dir():
      manifest_builds = [
          _manifest_build(path)
          for path in sorted(self._manifests.iterdir())
          if _is_manifest_file(path)
      ]
      manifest_builds.sort(key=lambda build: build.id)
      manifest_builds.sort(
          key=lambda build: _commit_time(build.commit_date),
          reverse=True,
      )
      seen_ids = {b.id for b in builds}
      for build in manifest_builds:
        if build.id not in seen_ids:
          builds.append(build)
          seen_ids.add(build.id)
    development = self._development
    if development is not None and development.is_file():
      builds.append(
          Build(
              DEVELOPMENT,
              development,
              sha256={},
              reason='',
              **_development_commit(development),
          )
      )
    if self._pytorch is not None:
      reason = ''
      if shutil.which(self._pytorch[0]) is None:
        reason = f'{self._pytorch[0]} is not there' + (
            f'; {self._pytorch_setup}' if self._pytorch_setup else ''
        )
      builds.append(
          Build(
              PYTORCH,
              pathlib.Path(self._pytorch[0]),
              commit='',
              commit_date='',
              cl='',
              sha256={},
              reason=reason,
              runtime=PYTORCH_RUNTIME,
              command=self._pytorch,
              model_mode=MODEL_MODE_IN_PLACE,
          )
      )
    single = len(self._externals) == 1
    for runtime_name, command in self._externals.items():
      reason = ''
      if shutil.which(command[0]) is None:
        reason = f'{command[0]} is not there'
      builds.append(
          Build(
              EXTERNAL if single else external_id(runtime_name),
              pathlib.Path(command[0]),
              commit='',
              commit_date='',
              cl='',
              sha256={},
              reason=reason,
              runtime=runtime_name,
              command=command,
              model_mode=MODEL_MODE_IN_PLACE,
          )
      )
    if target is not None:
      return [b for b in builds if b.target == target]
    return builds

  def is_in_place(self, build_id: str | None) -> bool:
    """Whether `build_id` reads its model in place (`--model_dir`)."""
    if is_in_place(build_id):
      return True
    if not build_id:
      return False
    build = next((b for b in self.list(TARGET_LOCAL) if b.id == build_id), None)
    return build is not None and build.model_mode == MODEL_MODE_IN_PLACE

  def apk(self, build_id: str) -> tuple[pathlib.Path, str]:
    """Returns `(apk_path, sha256)` for an Android manifest build, verified."""
    build = next(
        (b for b in self.list(TARGET_ANDROID) if b.id == build_id), None
    )
    if build is None:
      raise NotThereError(
          f'The Android runner build {build_id} is not available',
          'build or register it again',
      )
    if not build.available:
      raise RuntimeError(f'{build.label} cannot be launched: {build.reason}')
    _verify_sha256(build)
    apk_sha = build.sha256.get(build.runner.name) or _sha256(build.runner)
    if not apk_sha:
      raise RuntimeError(f'{build.label} APK cannot be read: {build.runner}')
    return build.runner, apk_sha

  def command(self, build_id: str | None) -> tuple[str, ...]:
    """Returns the command that runs a build, checked as runner() does.

    Args:
      build_id: A build's id, as a Session chose it; None for none.

    Raises:
      NotThereError: No build was chosen, or it is no longer there.
      RuntimeError: It cannot be launched, or a file of it changed.
    """
    if build_id == PYTORCH:
      if self._pytorch is None:
        raise NotThereError(
            'This server runs no PyTorch runner',
            'start it with --pytorch_runner',
        )
      build = next(b for b in self.list() if b.id == PYTORCH)
      if not build.available:
        raise RuntimeError(f'{build.label} cannot be launched: {build.reason}.')
      return self._pytorch
    if is_external(build_id):
      if not self._externals:
        raise NotThereError(
            'This server runs no external runner',
            'start it with --external_runner',
        )
      if build_id == EXTERNAL:
        if len(self._externals) != 1:
          raise NotThereError(
              'This server runs multiple external runners',
              'choose the build for a specific external runtime',
          )
        runtime_name = next(iter(self._externals))
      else:
        runtime_name = build_id.split(':', 1)[1]
        if runtime_name not in self._externals:
          raise NotThereError(
              f'This server runs no {runtime_name} runner',
              'start it with --external_runner',
          )
      expected_id = external_id(runtime_name)
      build = next(
          b
          for b in self.list(TARGET_LOCAL)
          if b.id in (EXTERNAL, expected_id)
          and b.runtime == runtime_name
          and b.manifest_path is None
      )
      if not build.available:
        raise RuntimeError(f'{build.label} cannot be launched: {build.reason}.')
      return self._externals[runtime_name]
    if build_id:
      manifest = next(
          (
              b
              for b in self.list(TARGET_LOCAL)
              if b.id == build_id and b.manifest_path is not None
          ),
          None,
      )
      if manifest is not None:
        if not manifest.available:
          raise RuntimeError(
              f'{manifest.label} cannot be launched: {manifest.reason}'
          )
        _verify_sha256(manifest)
        return manifest.command or (str(manifest.runner),)
    return (str(self.runner(build_id)),)

  def runner(self, build_id: str | None) -> pathlib.Path:
    """Returns the runner of a build to launch, once its files are checked.

    Each file of a kept build must still have the SHA-256 build.json
    records; the development build is run as it is.

    Args:
        build_id: A build's id, as a Session chose it; None for none.

    Raises:
        NotThereError: No build was chosen, or it is no longer there.
        RuntimeError: It cannot be launched, or a file of it changed since
          it was kept.
    """
    if not build_id:
      raise NotThereError('No runner version was chosen', '')
    build = next((b for b in self.list(TARGET_LOCAL) if b.id == build_id), None)
    if build is None:
      if build_id == DEVELOPMENT:
        raise NotThereError(
            'The development build of the runner is no longer on this computer',
            'build it again',
        )
      raise NotThereError(
          f'The runner for LiteRT-LM {build_id[:12]} is no longer kept '
          'on this computer',
          'keep it again',
      )
    if not build.available:
      raise RuntimeError(f'{build.label} cannot be launched: {build.reason}')
    for name, expected in build.sha256.items():
      if _sha256(build.runner.parent / name) != expected:
        raise RuntimeError(
            f'{build.label} was changed after it was kept: {name} does '
            'not match the SHA-256 in its build.json. Keep it again.'
        )
    return build.runner


def _kept_build(directory: pathlib.Path) -> Build:
  """Reads a kept build's directory; launches nothing, hashes nothing."""
  commit = directory.name
  runner = directory / _RUNNER

  def unavailable(reason: str, facts: dict[str, Any] | None = None) -> Build:
    facts = facts or {}
    return Build(
        commit,
        runner,
        commit,
        _string(facts.get('commit_date')),
        _string(facts.get('cl')),
        {},
        reason,
    )

  try:
    facts = _read_json(directory / _BUILD_JSON)
  except (OSError, ValueError) as error:
    return unavailable(
        f'{_BUILD_JSON} cannot be read ({error}). Keep it again.'
    )
  sha256 = facts.get('sha256')
  if (
      not isinstance(sha256, dict)
      or not all(
          isinstance(name, str) and isinstance(value, str)
          for name, value in sha256.items()
      )
      or any('/' in name or name.startswith('.') for name in sha256)
  ):
    return unavailable(
        f'{_BUILD_JSON} lists no SHA-256 of its files. Keep it again.',
        facts,
    )
  if facts.get('commit') != commit:
    return unavailable(
        f'{_BUILD_JSON} names LiteRT-LM {_string(facts.get("commit"))!r}, '
        'not the commit of its directory. Keep it again.',
        facts,
    )
  for name in (_RUNNER, *LIBRARIES):
    if name not in sha256:
      what = 'the runner' if name == _RUNNER else name
      return unavailable(
          f'{_BUILD_JSON} lists no SHA-256 of {what}. Keep it again.',
          facts,
      )
  for name in sorted(sha256):
    if not (directory / name).is_file():
      return unavailable(f'{name} is missing. Keep it again.', facts)
  # A library or program it was not kept with could be loaded or run
  # unchecked.
  for path in sorted(directory.iterdir()):
    if path.name not in sha256 and _loadable(path):
      return unavailable(
          f'{path.name} is not one of the files it was kept with. '
          'Keep it again.',
          facts,
      )
  return Build(
      commit,
      runner,
      commit,
      _string(facts.get('commit_date')),
      _string(facts.get('cl')),
      dict(sha256),
      '',
  )


def _loadable(path: pathlib.Path) -> bool:
  """Whether a file of a kept build's directory is a library or program."""
  try:
    return path.is_file() and (
        path.suffix == '.dylib' or bool(path.stat().st_mode & 0o111)
    )
  except OSError:
    return True


def _commit_time(commit_date: str) -> datetime.datetime:
  """When a commit was made, from its ISO 8601 date with an offset.

  A date that cannot be read, or has no offset, cannot be ordered against
  the others: _UNDATED.

  Args:
    commit_date: An ISO 8601 date string.

  Returns:
    The parsed datetime with timezone, or _UNDATED if invalid/offset-less.
  """
  try:
    time = datetime.datetime.fromisoformat(commit_date)
  except ValueError:
    return _UNDATED
  return time if time.tzinfo is not None else _UNDATED


def _development_commit(runner: pathlib.Path) -> dict[str, Any]:
  """The development build's commit, date and CL, if known without a run.

  A kept build's copy has its build.json beside it. A runner Bazel built
  loads liblitert-lm.dylib from the LiteRT-LM repository its runfiles
  manifest names, whose commit.json names the commit; Bazel fetches that
  repository again when the commit changes, so a commit.json newer than
  the runner may not be the one it was linked against, and is not used.

  Args:
    runner: The path to the runner executable.

  Returns:
    `commit`, `commit_date` and `cl`, each '' when not known.
  """
  facts = {}
  try:
    beside = runner.parent / _BUILD_JSON
    if beside.is_file():
      facts = _read_json(beside)
    else:
      commit_json = _repository_commit_json(runner)
      if (
          commit_json is not None
          and commit_json.stat().st_mtime <= runner.stat().st_mtime
      ):
        facts = _read_json(commit_json)
  except (OSError, ValueError):
    facts = {}
  commit = _string(facts.get('commit'))
  if not _COMMIT.fullmatch(commit):
    return {'commit': '', 'commit_date': '', 'cl': ''}
  return {
      'commit': commit,
      'commit_date': _string(facts.get('commit_date')),
      'cl': _string(facts.get('cl')),
  }


def _repository_commit_json(runner: pathlib.Path) -> pathlib.Path | None:
  """The commit.json beside the LiteRT-LM library a Bazel runner loads."""
  manifest = runner.with_name(runner.name + '.runfiles_manifest')
  if not manifest.is_file():
    return None
  for line in manifest.read_text(encoding='utf-8').splitlines():
    name, _, target = line.partition(' ')
    if name.endswith('/' + _LIBRARY) and target:
      return pathlib.Path(os.path.realpath(target)).parent / 'commit.json'
  return None


def _read_json(path: pathlib.Path) -> dict[str, Any]:
  """The JSON object of a file; ValueError if it holds something else."""
  with open(path, encoding='utf-8') as file:
    value = json.load(file)
  if not isinstance(value, dict):
    raise ValueError('not a JSON object')
  return value


def _string(value: object) -> str:
  return value if isinstance(value, str) else ''


_RESERVED_MANIFEST_IDS = frozenset(
    {DEVELOPMENT, PYTORCH, EXTERNAL, 'installed'}
)


def _is_reserved_manifest_id(build_id: str) -> bool:
  return build_id in _RESERVED_MANIFEST_IDS or is_external(build_id)


def write_manifest(
    manifests_dir: pathlib.Path, data: Mapping[str, Any]
) -> pathlib.Path:
  """Atomically writes one runner manifest JSON into `manifests_dir`."""
  build_id = _string(data.get('id'))
  if (
      not build_id
      or '/' in build_id
      or '\\' in build_id
      or build_id.startswith('.')
      or _is_reserved_manifest_id(build_id)
  ):
    raise ValueError(f'Invalid runner manifest id: {build_id!r}')
  manifests_dir.mkdir(parents=True, exist_ok=True)
  destination = manifests_dir / f'{build_id}.json'
  staging = manifests_dir / f'.{build_id}.{uuid.uuid4().hex}.tmp'
  try:
    staging.write_text(
        json.dumps(dict(data), indent=2, sort_keys=True) + '\n',
        encoding='utf-8',
    )
    os.replace(staging, destination)
  except BaseException:
    staging.unlink(missing_ok=True)
    raise
  return destination


def _is_manifest_file(path: pathlib.Path) -> bool:
  """Whether `path` is a top-level `*.json` manifest file (not temp/hidden)."""
  return (
      path.is_file()
      and path.suffix == '.json'
      and not path.name.startswith('.')
  )


def _safe_managed_dir(path: pathlib.Path, managed_root: pathlib.Path) -> bool:
  """Whether `path` is a non-symlink directory contained within `managed_root`."""
  if path.is_symlink():
    return False
  try:
    resolved_parent = path.parent.resolve()
    resolved = resolved_parent / path.name
    return resolved != managed_root and resolved.is_relative_to(managed_root)
  except OSError:
    return False


def _verify_sha256(build: Build) -> None:
  """Verifies each file recorded in `build.sha256` beside `build.runner`."""
  for name, expected in build.sha256.items():
    actual = _sha256(build.runner.parent / name)
    if not actual or actual != expected:
      raise RuntimeError(
          f'{build.label} was changed after it was kept: {name} does '
          'not match the SHA-256 in its manifest. Keep it again.'
      )


def _manifest_build(path: pathlib.Path) -> Build:
  """Reads one `runners.d/*.json` manifest; launches nothing, hashes nothing."""
  fallback_id = path.stem

  def unavailable(
      reason: str,
      facts: dict[str, Any] | None = None,
      target: str = TARGET_LOCAL,
  ) -> Build:
    facts = facts or {}
    return Build(
        _string(facts.get('id')) or fallback_id,
        path,
        _string(facts.get('commit')),
        _string(facts.get('commit_date')),
        _string(facts.get('cl')),
        {},
        reason,
        runtime=_string(facts.get('runtime')) or LITERT_LM,
        target=target,
        custom_label=_string(facts.get('label')),
        managed=facts.get('managed') is True,
        manifest_path=path,
        artifact_dir=None,
    )

  try:
    facts = _read_json(path)
  except (OSError, ValueError) as error:
    return unavailable(f'{path.name} cannot be read ({error}).')

  build_id = _string(facts.get('id')) or fallback_id
  if _is_reserved_manifest_id(build_id):
    return unavailable(f'{path.name} uses reserved id {build_id!r}.', facts)
  target = _string(facts.get('target')) or TARGET_LOCAL
  if target not in _VALID_TARGETS:
    return unavailable(f'{path.name} has unknown target {target!r}.', facts)

  runtime = _string(facts.get('runtime')) or LITERT_LM
  model_mode = _string(facts.get('model_mode')) or MODEL_MODE_UPLOAD
  if model_mode not in _VALID_MODEL_MODES:
    return unavailable(
        f'{path.name} has unknown model_mode {model_mode!r}.', facts, target
    )

  sha256_raw = facts.get('sha256')
  sha256: dict[str, str] = {}
  if sha256_raw is not None:
    if not isinstance(sha256_raw, dict) or not all(
        isinstance(k, str)
        and k
        and '/' not in k
        and '\\' not in k
        and not k.startswith('.')
        and isinstance(v, str)
        and bool(_SHA256_HEX.fullmatch(v.lower()))
        for k, v in sha256_raw.items()
    ):
      return unavailable(f'{path.name} has invalid sha256 map.', facts, target)
    sha256 = {k: v.lower() for k, v in sha256_raw.items()}

  artifact_raw = _string(facts.get('artifact_dir'))
  artifact_dir = pathlib.Path(artifact_raw) if artifact_raw else None
  managed = facts.get('managed') is True
  custom_label = _string(facts.get('label'))
  source_spec = _string(facts.get('source_spec'))

  if target == TARGET_ANDROID:
    apk_raw = _string(facts.get('apk_path'))
    if not apk_raw:
      return unavailable(f'{path.name} has no apk_path.', facts, target)
    apk_path = pathlib.Path(apk_raw)
    reason = '' if apk_path.is_file() else f'{apk_path} is missing.'
    return Build(
        build_id,
        apk_path,
        _string(facts.get('commit')),
        _string(facts.get('commit_date')),
        _string(facts.get('cl')),
        sha256,
        reason,
        runtime=runtime,
        target=TARGET_ANDROID,
        model_mode=MODEL_MODE_UPLOAD,
        custom_label=custom_label,
        managed=managed,
        manifest_path=path,
        artifact_dir=artifact_dir,
        source_spec=source_spec,
    )

  raw_command = facts.get('command')
  if (
      not isinstance(raw_command, list)
      or not raw_command
      or not all(isinstance(part, str) and part for part in raw_command)
  ):
    return unavailable(f'{path.name} has no command.', facts, target)
  command = tuple(raw_command)
  runner_path = pathlib.Path(command[0])
  reason = ''
  if not runner_path.is_file():
    resolved_exe = shutil.which(command[0])
    if resolved_exe is None:
      reason = f'{command[0]} is not there.'
    else:
      runner_path = pathlib.Path(resolved_exe)
  if not reason and sha256:
    for name in sorted(sha256):
      if not (runner_path.parent / name).is_file():
        reason = f'{name} is missing.'
        break
  return Build(
      build_id,
      runner_path,
      _string(facts.get('commit')),
      _string(facts.get('commit_date')),
      _string(facts.get('cl')),
      sha256,
      reason,
      runtime=runtime,
      command=command,
      target=TARGET_LOCAL,
      model_mode=model_mode,
      custom_label=custom_label,
      managed=managed,
      manifest_path=path,
      artifact_dir=artifact_dir,
      source_spec=source_spec,
  )


def _sha256(path: pathlib.Path) -> str:
  """The SHA-256 of a file; '' when it cannot be read."""
  digest = hashlib.sha256()
  try:
    with open(path, 'rb') as file:
      while chunk := file.read(_CHUNK):
        digest.update(chunk)
  except OSError:
    return ''
  return digest.hexdigest()
