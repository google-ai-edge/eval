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

"""Transformers version discovery and compatibility checks.

Prefers the already-loaded ``transformers.__version__`` when present (for
dual-version or packaged environments without matching ``.dist-info`` metadata)
and falls back to ``importlib.metadata.version("transformers")``, without ever
importing ``transformers``.
"""

from collections.abc import Mapping
import importlib.metadata
import re
import sys

# Inclusive lower bound and exclusive upper bound for compatible Transformers
# releases: >=5.17.0, <6.0.0.
MIN_TRANSFORMERS_VERSION: tuple[int, int, int] = (5, 17, 0)
MAX_TRANSFORMERS_VERSION_EXCLUSIVE: tuple[int, int, int] = (6, 0, 0)

# Discrete versions within [MIN_TRANSFORMERS_VERSION,
# MAX_TRANSFORMERS_VERSION_EXCLUSIVE) known to be incompatible, mapped to the
# rationale logged/raised to users.
INCOMPATIBLE_TRANSFORMERS_VERSIONS: dict[str, str] = {
    # Example:
    # "5.99.0": "Breaking DynamicCache layout change (see issue #1234).",
}

_VERSION_RE = re.compile(
    r"^(?P<major>\d+)\.(?P<minor>\d+)\.(?P<patch>\d+)"
    r"(?P<pre>(?:a|b|rc)\d+)?"
    r"(?:\.post\d+)?"
    r"(?P<dev>\.dev\d+)?"
    r"(?:\+[0-9a-zA-Z._-]+)?$"
)


def _format_version(version: tuple[int, int, int]) -> str:
  return ".".join(str(part) for part in version)


def _parse_version(version: str) -> tuple[tuple[int, int, int], bool] | None:
  """Parses a PEP 440 version string into ``((major, minor, patch), is_pre)``."""
  match = _VERSION_RE.match(version)
  if match is None:
    return None
  release = (
      int(match.group("major")),
      int(match.group("minor")),
      int(match.group("patch")),
  )
  is_prerelease = bool(match.group("pre") or match.group("dev"))
  return release, is_prerelease


def get_transformers_version() -> str | None:
  """Returns the loaded or installed Transformers version without importing it.

  Prefers the already-loaded ``transformers.__version__`` when present (needed
  in dual-version environments where distribution metadata may resolve to a
  different major version than the loaded module), and falls back to
  ``importlib.metadata.version("transformers")`` otherwise.
  """
  package = sys.modules.get("transformers")
  if package is not None and hasattr(package, "__version__"):
    version = getattr(package, "__version__", None)
    return version if isinstance(version, str) else None
  try:
    return importlib.metadata.version("transformers")
  except importlib.metadata.PackageNotFoundError:
    return None


def check_transformers_version(
    version: str | None = None,
    *,
    incompatible_versions: Mapping[str, str] | None = None,
) -> tuple[bool, str | None]:
  """Checks whether the Transformers version is compatible.

  Args:
    version: Explicit version string to check; defaults to the loaded/installed
      Transformers version from ``get_transformers_version()``.
    incompatible_versions: Optional override for the discrete incompatible
      version map (defaults to ``INCOMPATIBLE_TRANSFORMERS_VERSIONS``).

  Returns:
    ``(True, None)`` when compatible, or ``(False, reason)`` when incompatible.
  """
  if version is None:
    version = get_transformers_version()
  min_str = _format_version(MIN_TRANSFORMERS_VERSION)
  max_str = _format_version(MAX_TRANSFORMERS_VERSION_EXCLUSIVE)

  if not isinstance(version, str) or not version.strip():
    return (
        False,
        f"requires transformers>={min_str},<{max_str}; could not determine"
        f" loaded version ({version!r})",
    )

  cleaned = version.strip()
  blocklist = (
      INCOMPATIBLE_TRANSFORMERS_VERSIONS
      if incompatible_versions is None
      else incompatible_versions
  )
  if cleaned in blocklist:
    rationale = blocklist[cleaned]
    return (
        False,
        f"transformers=={cleaned} is known to be incompatible: {rationale}",
    )

  parsed = _parse_version(cleaned)
  if parsed is None:
    return (
        False,
        f"requires transformers>={min_str},<{max_str}; unparseable version"
        f" {version!r}",
    )

  release, is_prerelease = parsed
  normalized = _format_version(release)
  if normalized in blocklist:
    rationale = blocklist[normalized]
    return (
        False,
        f"transformers=={cleaned} is known to be incompatible: {rationale}",
    )

  if (
      release < MIN_TRANSFORMERS_VERSION
      or (release == MIN_TRANSFORMERS_VERSION and is_prerelease)
      or release >= MAX_TRANSFORMERS_VERSION_EXCLUSIVE
  ):
    return (
        False,
        f"requires transformers>={min_str},<{max_str}; loaded version is"
        f" {version!r}",
    )

  return True, None
