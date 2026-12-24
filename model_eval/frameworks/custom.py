# Copyright 2026 The ODML Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Custom evaluation framework implementation."""

from collections.abc import Iterable, Iterator, Mapping, Sequence
import contextlib
import itertools
import json
import math
import os
import sys
import time
from typing import Any, NamedTuple, TypeVar, cast

from absl import logging
from model_eval.custom_tasks import base as tasks_base
from model_eval.custom_tasks import loaders
from model_eval.custom_tasks import registry as tasks_registry
from model_eval.frameworks import base
from model_eval.frameworks import registry
from model_eval.frameworks import utils as framework_utils
from model_eval.runners import base as runners_base
from model_eval.utils import introspection
import httpx
import tqdm

# Per-request timeout used unless the runner sets `request_timeout_sec`.
_DEFAULT_REQUEST_TIMEOUT_SEC = 120.0
# Error recorded for requests after an earlier request of the same row failed.
_SKIPPED_ERROR = "skipped: an earlier request failed"
# Maximum number of response body characters kept in a recorded error.
_MAX_ERROR_CHARS = 500

_T = TypeVar("_T")

# Framework-level eval args consumed here (not forwarded as task args).
INFERENCE_ONLY_ARG = "inference_only"
SCORE_FROM_SAMPLES_ARG = "score_from_samples"
# Task arg overriding `CustomTask.max_turns`. It stays visible to callable
# datasets, turn drivers, and `metric_fn`, but is not passed to file datasets,
# which accept no task args.
MAX_TURNS_ARG = "max_turns"


def _apply_limit(rows: Iterable[_T], limit: int | float) -> Iterator[_T]:
  """Slices a dataset using an absolute count limit or a percentage fraction.

  An absolute limit is applied lazily, so rows past the limit are never
  produced. A fractional limit needs the dataset size and loads all rows.

  Args:
      rows: The input dataset rows to sample from.
      limit: Absolute integer count or a float representing a fraction.

  Returns:
      An iterator over the sliced rows.
  """
  if isinstance(limit, float) and limit < 1:
    rows_list = list(rows)
    return iter(rows_list[: int(math.ceil(len(rows_list) * limit))])
  return itertools.islice(rows, int(limit))


def _apply_samples(
    rows: Iterable[_T], samples_val: Any, task_name: str
) -> Iterator[_T]:
  """Filters a dataset by keeping precise row indices or resolving range slices.

  Index lists, ranges ("start-end") and comma-separated indices are applied
  lazily, stopping after the largest requested index. Slice expressions
  ("start:stop:step") may be open-ended and load all rows.

  Args:
      rows: The dataset rows to slice from.
      samples_val: A dictionary mapping task names to indices/ranges, a list of
        indices, or a slice expression string.
      task_name: The specific name of the current task being evaluated.

  Raises:
      ValueError: If samples_val is not a dict, str, or list.

  Returns:
      An iterator over the filtered dataset rows, in dataset order.
  """
  if not isinstance(samples_val, (dict, str, list)):
    raise ValueError(
        "Invalid type for samples: expected dict, str, or list, got"
        f" {type(samples_val).__name__}"
    )

  if isinstance(samples_val, dict):
    if task_name in samples_val:
      task_expr = samples_val[task_name]
    else:
      return iter(rows)
  else:
    task_expr = samples_val

  if isinstance(task_expr, list):
    if any(i < 0 for i in task_expr):
      # Negative indices count from the end, which needs all rows.
      rows_list = list(rows)
      return (
          rows_list[i]
          for i in task_expr
          if -len(rows_list) <= i < len(rows_list)
      )
    indices = task_expr
  elif ":" in str(task_expr):
    rows_list = list(rows)
    return (
        rows_list[i]
        for i in loaders.parse_samples(str(task_expr), len(rows_list))
    )
  else:
    indices = loaders.parse_samples(str(task_expr), sys.maxsize)
  if not indices:
    return iter(())
  head = itertools.islice(rows, max(indices) + 1)
  if indices != sorted(set(indices)):
    # Unsorted or repeated indices keep the requested order, so the rows up
    # to the largest index are buffered.
    head_list = list(head)
    return (head_list[i] for i in indices if i < len(head_list))
  wanted = set(indices)
  return (row for i, row in enumerate(head) if i in wanted)


def _select_rows(
    rows: Iterable[_T],
    task_name: str,
    limit: int | float | None,
    sample_range: tuple[int, int] | None,
    samples: Any,
) -> Iterator[_T]:
  """Validates slicing options and returns an iterator over selected rows."""
  if limit is not None and sample_range is not None:
    raise ValueError(
        "Only one of 'limit' or 'sample_range' can be set, not both."
    )
  if sample_range is not None and samples is not None:
    raise ValueError(
        "Only one of 'sample_range' or 'samples' can be set, not both."
    )
  if limit is not None and samples is not None:
    raise ValueError("Only one of 'limit' or 'samples' can be set, not both.")
  if sample_range is not None:
    samples = f"{sample_range[0]}-{sample_range[1]}"
  if limit is not None:
    return _apply_limit(rows, limit)  # pyrefly: ignore[bad-argument-type, bad-return]
  if samples is not None:
    return _apply_samples(rows, samples, task_name)  # pyrefly: ignore[bad-argument-type, bad-return]
  return iter(rows)


def _post_one(
    http_client: httpx.Client, url: str, body: dict[str, Any]
) -> tuple[Any, str | None, tasks_base.RequestTelemetry]:
  """POSTs one JSON request body to `url`.

  Args:
    http_client: HTTP client used to issue the POST request.
    url: Full endpoint URL (`{server_url}/{endpoint}`).
    body: JSON request body.

  Returns:
    A tuple `(response, error, telemetry)`: the decoded JSON response (None on
    failure), None or a description of the failure, and a `RequestTelemetry`
    dict with the client-observed wall-clock seconds spent on the request.
  """
  response: Any = None
  error: str | None = None
  start = time.perf_counter()
  try:
    resp = http_client.post(url, json=body)
    if resp.is_error:
      error = f"HTTP {resp.status_code}: {resp.text[:_MAX_ERROR_CHARS]}"
    else:
      response = resp.json()
  except (httpx.HTTPError, ValueError) as e:
    # ValueError covers a response body that is not valid JSON.
    error = f"{type(e).__name__}: {e}"
  return response, error, {"latency_sec": time.perf_counter() - start}


def _post_all(
    http_client: httpx.Client, url: str, requests: tasks_base.Requests
) -> tuple[
    list[Any], list[str | None], list[tasks_base.RequestTelemetry | None]
]:
  """POSTs each JSON request body in `requests` to `url` in order.

  Requests in a row often depend on each other (e.g. index, then query), so
  once one fails the remaining requests in that row are skipped. Failures are
  recorded rather than raised so a single bad row does not abort a long run.

  Args:
    http_client: HTTP client used to issue POST requests.
    url: Full endpoint URL (`{server_url}/{endpoint}`).
    requests: List of JSON request bodies for the row.

  Returns:
    A tuple `(responses, errors, telemetry)` of equal length:
    - `responses[i]` is the decoded JSON response on success, or None on
      failure/skip.
    - `errors[i]` is None on success, or a description of the failure/skip.
    - `telemetry[i]` is a `RequestTelemetry` dict (`{"latency_sec": ...}` with
      the client-observed wall-clock seconds spent on the request, including
      transport), or None if it was skipped.
  """
  responses: list[Any] = []
  errors: list[str | None] = []
  telemetry: list[tasks_base.RequestTelemetry | None] = []
  failed = False
  for body in requests:
    if failed:
      responses.append(None)
      errors.append(_SKIPPED_ERROR)
      telemetry.append(None)
      continue
    response, error, entry = _post_one(http_client, url, body)
    responses.append(response)
    errors.append(error)
    telemetry.append(entry)
    failed = error is not None
  return responses, errors, telemetry


class _ConversationOutcome(NamedTuple):
  """How a conversation driven by `CustomTask.turn_driver` ended.

  Attributes:
    stop_reason: A `tasks_base.STOP_*` constant or a driver-supplied
      `TurnDecision.stop_reason`.
    driver_error: The turn driver failure when `stop_reason` is
      `STOP_DRIVER_ERROR`, else None.
  """

  stop_reason: str
  driver_error: str | None = None


class _Conversation(NamedTuple):
  """Requests sent for one row by a turn driver, and their results.

  Attributes:
    requests: The request bodies actually POSTed, one per attempted turn.
    responses: Decoded JSON responses, None for a failed request.
    errors: None on success, or a description of the request failure.
    telemetry: Per-request `RequestTelemetry`.
    outcome: How the conversation ended.
  """

  requests: tasks_base.Requests
  responses: list[Any]
  errors: list[str | None]
  telemetry: list[tasks_base.RequestTelemetry | None]
  outcome: _ConversationOutcome


def _resolve_max_turns(
    task: tasks_base.CustomTask, task_args: tasks_base.TaskArgs
) -> int:
  """Returns the turn cap from the `max_turns` task arg, task, or default.

  The task arg wins unless it is unset or None. It must be a positive integer or
  a string of one (e.g. from `--eval-args max_turns=8`); booleans and floats are
  rejected rather than truncated.
  """
  value = task_args.get(MAX_TURNS_ARG)
  if value is None:
    value = task.max_turns
  if value is None:
    return tasks_base.DEFAULT_MAX_TURNS
  error = f"'max_turns' must be a positive integer; got {value!r}."
  if isinstance(value, bool) or not isinstance(value, (int, str)):
    raise ValueError(error)
  try:
    max_turns = int(value)
  except ValueError as e:
    raise ValueError(error) from e
  if max_turns <= 0:
    raise ValueError(error)
  return max_turns


def _next_turn(
    turn_driver: tasks_base.NextRequestFn | tasks_base.TurnDriver,
    turn_index: int,
    requests: Sequence[dict[str, Any]],
    responses: Sequence[Any],
    row: tasks_base.DatasetRow,
    task_args: tasks_base.TaskArgs,
) -> tasks_base.TurnDecision:
  """Asks `turn_driver` for the next turn and normalizes the answer."""
  if isinstance(turn_driver, tasks_base.TurnDriver):
    result = turn_driver.next_request(
        turn_index, requests, responses, row, task_args
    )
  else:
    result = turn_driver(turn_index, requests, responses, row, task_args)
  if result is None:
    return tasks_base.TurnDecision(stop_reason=tasks_base.STOP_COMPLETED)
  if isinstance(result, tasks_base.TurnDecision):
    return result
  if not isinstance(result, Mapping):
    return tasks_base.TurnDecision(
        error=(
            f"Turn driver returned {type(result).__name__}; expected a dict,"
            " a TurnDecision, or None."
        )
    )
  return tasks_base.TurnDecision(request=dict(result))


def _post_turns(
    http_client: httpx.Client,
    url: str,
    turn_driver: tasks_base.NextRequestFn | tasks_base.TurnDriver,
    row: tasks_base.DatasetRow,
    task_args: tasks_base.TaskArgs,
    max_turns: int,
) -> _Conversation:
  """Runs one multi-turn conversation built turn by turn by `turn_driver`.

  Each turn's request is built from the previous responses and POSTed to
  `url`. The conversation stops when the driver ends it, the driver fails, a
  request fails (a failed turn invalidates the rest of a stateful
  conversation), or `max_turns` requests were sent. At the cap, the driver is
  asked once more so a conversation it ends right there counts as completed;
  that request is never sent. Driver and request failures are recorded (and
  driver exceptions logged) rather than raised so a single bad row does not
  abort a long run, and only the POST is timed, so driver latency (e.g. a
  simulated user's LLM call) never counts towards request telemetry.

  Args:
    http_client: HTTP client used to issue POST requests.
    url: Full endpoint URL (`{server_url}/{endpoint}`).
    turn_driver: Builds each turn's request.
    row: The dataset row being evaluated.
    task_args: The merged task args passed to `turn_driver`.
    max_turns: Maximum number of requests to send.

  Returns:
    The requests sent, with their responses, errors, telemetry, and outcome.
  """
  requests: tasks_base.Requests = []
  responses: list[Any] = []
  errors: list[str | None] = []
  telemetry: list[tasks_base.RequestTelemetry | None] = []
  outcome: _ConversationOutcome | None = None
  turn_index = 0
  while outcome is None:
    try:
      decision = _next_turn(
          turn_driver,
          turn_index,
          tuple(requests),
          tuple(responses),
          row,
          task_args,
      )
    except Exception as e:  # pylint: disable=broad-exception-caught
      # A per-turn driver failure (e.g. a simulated user's LLM call) only ends
      # this row; configuration errors belong in `TurnDriver.setup`, which is
      # not guarded and fails the run before any request is sent.
      logging.exception("Turn driver failed at turn %d.", turn_index)
      decision = tasks_base.TurnDecision(error=f"{type(e).__name__}: {e}")
    if decision.error is not None:
      outcome = _ConversationOutcome(
          tasks_base.STOP_DRIVER_ERROR, decision.error
      )
    elif decision.request is None:
      outcome = _ConversationOutcome(
          decision.stop_reason or tasks_base.STOP_COMPLETED
      )
    elif turn_index >= max_turns:
      logging.warning(
          "Conversation reached max_turns=%d before the turn driver ended it.",
          max_turns,
      )
      outcome = _ConversationOutcome(tasks_base.STOP_MAX_TURNS)
    else:
      response, error, entry = _post_one(http_client, url, decision.request)
      requests.append(decision.request)
      responses.append(response)
      errors.append(error)
      telemetry.append(entry)
      if error is not None:
        outcome = _ConversationOutcome(tasks_base.STOP_HTTP_ERROR)
      turn_index += 1
  return _Conversation(requests, responses, errors, telemetry, outcome)


@contextlib.contextmanager
def _turn_driver_session(
    turn_driver: tasks_base.NextRequestFn | tasks_base.TurnDriver | None,
    task_args: tasks_base.TaskArgs,
) -> Iterator[None]:
  """Runs `TurnDriver.setup` on entry and `TurnDriver.teardown` on exit.

  Plain `NextRequestFn` callables (and None) have no lifecycle.

  Args:
    turn_driver: The task's turn driver, if any.
    task_args: The merged task args passed to `TurnDriver.setup`.

  Yields:
    None, while the driver is set up.
  """
  if not isinstance(turn_driver, tasks_base.TurnDriver):
    yield
    return
  turn_driver.setup(task_args)
  try:
    yield
  finally:
    turn_driver.teardown()


def _with_request_outcomes(
    row: tasks_base.DatasetRow,
    telemetry: list[tasks_base.RequestTelemetry | None] | None,
    errors: list[str | None],
    outcome: _ConversationOutcome | None = None,
) -> tasks_base.DatasetRow:
  """Returns a shallow copy of `row` with request outcomes in its metadata.

  Copying keeps the dataset's own row objects untouched while exposing the
  per-request telemetry and errors (plus the conversation outcome for
  turn-driven rows) to `metric_fn` and `sample_input_fn`.

  Args:
    row: The dataset row that was just evaluated.
    telemetry: Per-request telemetry dicts, set as `metadata["telemetry"]`
      unless None (e.g. a samples file recorded without telemetry).
    errors: Per-request errors, set as `metadata["errors"]`.
    outcome: For turn-driven rows, how the conversation ended, set as
      `metadata["stop_reason"]` and, on driver failure,
      `metadata["driver_error"]`.

  Returns:
    A shallow copy of `row` with the outcomes in its metadata.
  """
  metadata: dict[str, Any] = dict(row.get("metadata") or {})
  if telemetry is not None:
    metadata["telemetry"] = telemetry
  metadata["errors"] = errors
  if outcome is not None:
    metadata["stop_reason"] = outcome.stop_reason
    if outcome.driver_error is not None:
      metadata["driver_error"] = outcome.driver_error
  copied: dict[str, Any] = dict(row)
  copied["metadata"] = metadata
  return cast(tasks_base.DatasetRow, copied)


def _with_sample_input(
    row: tasks_base.DatasetRow, sample_input: Any
) -> tasks_base.DatasetRow:
  """Returns a shallow copy of `row` with `metadata["sample_input"]` set.

  Turn-driven requests cannot be rebuilt from the dataset when scoring from
  samples, so tasks with a `sample_input_fn` get its recorded result here in
  both inline and `--score-from-samples` runs.

  Args:
    row: The dataset row being evaluated.
    sample_input: The row's `sample_input_fn` result.

  Returns:
    A shallow copy of `row` with `metadata["sample_input"]` set.
  """
  copied: dict[str, Any] = dict(row)
  copied["metadata"] = {
      **(row.get("metadata") or {}),
      "sample_input": sample_input,
  }
  return cast(tasks_base.DatasetRow, copied)


def _open_text(path: str) -> Any:
  """Opens `path` for reading."""
  if not os.path.exists(path):
    raise FileNotFoundError(f"Samples file does not exist: {path}")
  return open(path, "r", encoding="utf-8")


def _load_samples_file(path: str) -> dict[str, list[dict[str, Any]]]:
  """Loads a samples JSONL written by the pipeline, grouped by task name.

  Args:
    path: Path to a `run_<ts>_samples.jsonl` file.

  Raises:
    FileNotFoundError: If `path` does not exist.

  Returns:
    Mapping from task name to its sample records, in file order.
  """
  by_task: dict[str, list[dict[str, Any]]] = {}
  with _open_text(path) as f:
    for line in f:
      line = line.strip()
      if not line:
        continue
      rec = json.loads(line)
      by_task.setdefault(str(rec.get("task", "")), []).append(rec)
  return by_task


def _extract_saved_task_args(
    records: list[dict[str, Any]],
) -> tasks_base.TaskArgs:
  """Returns the `task_args` saved at the top level of sample records."""
  if not records:
    return {}
  saved = records[0].get("task_args")
  return dict(saved) if isinstance(saved, Mapping) else {}


class _EvaluatedRow(NamedTuple):
  """One evaluated dataset row.

  Attributes:
    row: The row passed to `metric_fn`, with request outcomes in its metadata.
    prediction: Decoded responses, one per request.
    errors: Per-request errors.
    sample_input: The sample's recorded `"input"`.
    raw_metadata: The dataset's own row metadata, if any.
    telemetry: Per-request telemetry, if recorded.
    outcome: How the conversation ended, for turn-driven rows.
  """

  row: tasks_base.DatasetRow
  prediction: list[Any]
  errors: list[str | None]
  sample_input: Any
  raw_metadata: dict[str, Any] | None
  telemetry: list[tasks_base.RequestTelemetry | None] | None
  outcome: _ConversationOutcome | None = None


def _run_metric_fn(
    task: tasks_base.CustomTask,
    evaluated: list[_EvaluatedRow],
    task_args: tasks_base.TaskArgs,
) -> dict[str, Any]:
  """Applies `task.metric_fn` to evaluated rows and `task_args`."""
  return task.metric_fn(
      (entry.prediction for entry in evaluated),
      (entry.row["ground_truth"] for entry in evaluated),
      (entry.row for entry in evaluated),
      task_args,
  )


def _sample_outputs(
    evaluated: list[_EvaluatedRow],
    task_args: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
  """Builds per-sample output records (the samples JSONL schema)."""
  outputs = []
  for entry in evaluated:
    out: dict[str, Any] = {
        "input": entry.sample_input,
        "prediction": entry.prediction,
        "errors": entry.errors,
    }
    if entry.telemetry is not None:
      out["telemetry"] = entry.telemetry
    if entry.outcome is not None:
      out["stop_reason"] = entry.outcome.stop_reason
      if entry.outcome.driver_error is not None:
        out["driver_error"] = entry.outcome.driver_error
    out["ground_truth"] = entry.row["ground_truth"]
    if entry.raw_metadata is not None:
      out["metadata"] = entry.raw_metadata
    if task_args:
      out["task_args"] = dict(task_args)
    outputs.append(out)
  return outputs


@registry.register_framework("custom")
class CustomFramework(base.AbstractEvalFramework):
  """Framework driving custom tasks against a runner's HTTP endpoint."""

  def evaluate(
      self,
      runner: runners_base.AbstractRunner | None,
      tasks: list[str],
      limit: int | float | None = None,
      sample_range: tuple[int, int] | None = None,
      batch_size: int | None = None,
      eval_args: dict[str, Any] | None = None,
  ) -> base.EvalResults:
    """Evaluates the runner across the specified custom tasks.

    Each row's `requests` are POSTed as JSON bodies in order to the task's
    `endpoint` (joined to `runner.server_url`). For tasks with a `turn_driver`,
    each turn's request is instead built by the driver from the previous
    responses, which enables multi-turn conversations such as
    `previous_response_id` chains or simulated users.

    Two staged modes are supported through framework-level eval args:

    * `inference_only=True`: requests are sent and per-sample outputs (including
      any non-empty `task_args`) are collected, but `metric_fn` is not run. The
      samples file written by the pipeline then serves as a cache of model
      outputs.
    * `score_from_samples=<path>`: no runner is used; rows, predictions,
      errors, telemetry, and saved `task_args` are reloaded from a previously
      written samples JSONL and only `metric_fn` runs. Remaining eval args
      override the `task_args` saved with the samples before they are passed
      to `metric_fn`, so scoring can be re-run with different settings.

    Args:
      runner: The target runner implementation responsible for server inference,
        or None when `score_from_samples` is set.
      tasks: A list of unique task names to look up and evaluate.
      limit: Optional limit on number of samples per task to generate.
      sample_range: Optional range of samples to evaluate.
      batch_size: Evaluation batch size, used for conflict checks/parity.
      eval_args: Optional evaluation arguments. `samples`, `inference_only`, and
        `score_from_samples` are consumed by the framework; all remaining
        entries are forwarded as `task_args` to each task's `dataset` and
        `metric_fn`, merged on top of `runner.server_args` (eval args take
        precedence on key collisions).

    Raises:
      ValueError: If conflicting limit/sample options are provided.

    Returns:
      An EvalResults instance containing all aggregated task metrics and
      outputs. The per-sample outputs contain the keys 'input', 'prediction',
      'errors', 'telemetry' (when run against a server or present in the
      samples file), 'stop_reason' and 'driver_error' (for tasks with a
      `turn_driver`; 'driver_error' only when the driver failed),
      'ground_truth', optional 'metadata', and optional 'task_args' (when
      non-empty, plus 'sample_index' when preserved from a re-scored samples
      file); 'input' is `task.sample_input_fn(row)` when set, else the row's
      `requests` (the requests actually sent, for tasks with a `turn_driver`).
    """
    eval_params = self._from_unified_eval_args(
        limit, sample_range, batch_size, eval_args
    )
    inference_only = framework_utils.parse_bool(
        eval_params.eval_args.pop(INFERENCE_ONLY_ARG, False)
    )
    score_from_samples = eval_params.eval_args.pop(SCORE_FROM_SAMPLES_ARG, None)
    if inference_only and score_from_samples:
      raise ValueError(
          f"Cannot set both '{INFERENCE_ONLY_ARG}' and"
          f" '{SCORE_FROM_SAMPLES_ARG}'."
      )
    samples = eval_params.eval_args.pop("samples", None)
    reg = tasks_registry.TaskRegistry.global_registry()
    all_results = {}
    all_samples = {}

    if score_from_samples:
      # Scoring-only stage: no runner or HTTP traffic is involved.
      records_by_task = _load_samples_file(str(score_from_samples))
      allow_single_task_fallback = len(tasks) == 1
      for name in tasks:
        task = reg.get_task(name)
        all_results[name], all_samples[name] = self._score_samples(
            task,
            records_by_task,
            limit=eval_params.limit,
            sample_range=eval_params.sample_range,
            samples=samples,
            task_args=eval_params.eval_args,
            allow_single_task_fallback=allow_single_task_fallback,
        )
      return base.EvalResults(
          framework_type="custom",
          aggregated_metrics=all_results,
          per_sample_outputs=all_samples,
          metadata={SCORE_FROM_SAMPLES_ARG: str(score_from_samples)},
      )

    if runner is None:
      raise ValueError(
          f"A runner is required unless '{SCORE_FROM_SAMPLES_ARG}' is provided."
      )
    task_args = eval_params.eval_args
    timeout_sec = runner.request_timeout_sec or _DEFAULT_REQUEST_TIMEOUT_SEC
    with httpx.Client(timeout=timeout_sec) as http_client:
      for name in tasks:
        task = reg.get_task(name)
        all_results[name], all_samples[name] = self._run_task(
            runner,
            task,
            http_client,
            limit=eval_params.limit,
            sample_range=eval_params.sample_range,
            samples=samples,
            task_args=task_args,
            inference_only=inference_only,
        )
    return base.EvalResults(
        framework_type="custom",
        aggregated_metrics=all_results,
        per_sample_outputs=all_samples,
        metadata={},
    )

  def _run_task(
      self,
      runner: runners_base.AbstractRunner,
      task: tasks_base.CustomTask,
      http_client: httpx.Client,
      *,
      limit: int | float | None = None,
      sample_range: tuple[int, int] | None = None,
      samples: Any = None,
      task_args: tasks_base.TaskArgs | None = None,
      inference_only: bool = False,
  ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Executes a single custom evaluation task against `task.endpoint`.

    Args:
      runner: The target runner exposing `server_url` and `server_args`.
      task: The CustomTask instance defining the endpoint, dataset, and metrics.
      http_client: Explicit httpx client instance to use for API calls.
      limit: Optional limit on number of samples per task to generate.
      sample_range: Optional range of samples to evaluate.
      samples: Optional explicit sample indices or dictionary map.
      task_args: Task-specific arguments, merged on top of `runner.server_args`
        and forwarded to `task.dataset` and `task.metric_fn`.
      inference_only: If True, skip `task.metric_fn` and return empty metrics.

    Raises:
      ValueError: If conflicting limit/sample options are provided, or the
        `max_turns` task arg is not a positive integer.

    Returns:
      A tuple `(metrics, sample_outputs)` where each entry in `sample_outputs`
      contains `'input'`, `'prediction'`, `'errors'`, `'telemetry'`,
      `'stop_reason'` and optional `'driver_error'` (for tasks with a
      `turn_driver`), `'ground_truth'`, optional `'metadata'`, and optional
      `'task_args'` (when non-empty).
    """
    url = f"{runner.server_url}/{task.endpoint}"
    evaluated: list[_EvaluatedRow] = []

    # Callable datasets and `metric_fn` receive the runner's server args (e.g.
    # `model_name`) beneath the task args from --eval-args; eval args win on
    # collision. File datasets cannot consume args, so only eval args (minus
    # the framework-read `max_turns`) are passed to the loader (and rejected if
    # non-empty).
    merged_task_args: tasks_base.TaskArgs = {
        **runner.server_args,
        **(task_args or {}),
    }
    if callable(task.dataset):
      dataset_args = merged_task_args
    else:
      dataset_args = dict(task_args or {})
      dataset_args.pop(MAX_TURNS_ARG, None)
    turn_driver = task.turn_driver
    max_turns = (
        _resolve_max_turns(task, merged_task_args)
        if turn_driver is not None
        else 0
    )

    with (
        _turn_driver_session(turn_driver, merged_task_args),
        contextlib.closing(
            loaders.load_dataset(task.dataset, dataset_args)
        ) as dataset,
    ):
      rows = _select_rows(dataset, task.name, limit, sample_range, samples)
      for row in tqdm.tqdm(rows, desc=f"Evaluating {task.name}"):
        raw_metadata = row.get("metadata")
        outcome: _ConversationOutcome | None = None
        if turn_driver is None:
          responses, errors, telemetry = _post_all(
              http_client, url, row["requests"]
          )
        else:
          conversation = _post_turns(
              http_client, url, turn_driver, row, merged_task_args, max_turns
          )
          responses = conversation.responses
          errors = conversation.errors
          telemetry = conversation.telemetry
          outcome = conversation.outcome
          row = cast(
              tasks_base.DatasetRow,
              {**row, "requests": conversation.requests},
          )
        row = _with_request_outcomes(row, telemetry, errors, outcome)
        sample_input = (
            task.sample_input_fn(row)
            if task.sample_input_fn is not None
            else row["requests"]
        )
        if turn_driver is not None and task.sample_input_fn is not None:
          row = _with_sample_input(row, sample_input)
        evaluated.append(
            _EvaluatedRow(
                row,
                responses,
                errors,
                sample_input,
                raw_metadata,
                telemetry,
                outcome,
            )
        )

    if inference_only:
      result: dict[str, Any] = {}
    else:
      result = _run_metric_fn(task, evaluated, merged_task_args)
    return result, _sample_outputs(evaluated, merged_task_args)

  def _score_samples(
      self,
      task: tasks_base.CustomTask,
      records_by_task: dict[str, list[dict[str, Any]]],
      *,
      limit: int | float | None = None,
      sample_range: tuple[int, int] | None = None,
      samples: Any = None,
      task_args: tasks_base.TaskArgs | None = None,
      allow_single_task_fallback: bool = True,
  ) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Runs `task.metric_fn` over records reloaded from a samples file.

    Args:
      task: The CustomTask whose metric function is applied.
      records_by_task: Sample records grouped by task name, as produced by
        `_load_samples_file`.
      limit: Optional limit on number of samples to score.
      sample_range: Optional range of samples to score.
      samples: Optional explicit sample indices or dictionary map.
      task_args: Eval args that override the `task_args` saved with the samples
        before they are passed to `task.metric_fn` (e.g. to re-score with a
        different metric configuration). Scoring from samples leaves
        `row["requests"]` empty for tasks that set `sample_input_fn`; tasks that
        also have a `turn_driver` still get the recorded sample input as
        `row["metadata"]["sample_input"]`, as in inline runs.
      allow_single_task_fallback: Whether a single-task samples file may be
        scored under a different task name when only one task is requested.

    Raises:
      ValueError: If the samples file has no records for the task.

    Returns:
      A tuple `(metrics, sample_outputs)` with the same shape as `_run_task`.
    """
    records = records_by_task.get(task.name)
    if (
        records is None
        and allow_single_task_fallback
        and len(records_by_task) == 1
    ):
      # A single-task samples file may be scored under a different task name.
      source_task, records = next(iter(records_by_task.items()))
      logging.warning(
          "No samples for task %r in samples file; scoring single-task records"
          " from %r instead.",
          task.name,
          source_task,
      )
    if not records:
      raise ValueError(
          f"No samples for task '{task.name}' in samples file; found tasks:"
          f" {sorted(records_by_task)}"
      )
    selected_records = list(
        _select_rows(records, task.name, limit, sample_range, samples)
    )
    overrides = dict(task_args or {})
    saved_task_args = _extract_saved_task_args(selected_records or records)
    effective_task_args: tasks_base.TaskArgs = {
        **saved_task_args,
        **overrides,
    }
    if task.sample_input_fn is not None and selected_records:
      logging.info(
          "Task %r sets sample_input_fn, so the original requests were not"
          " persisted; metric_fn receives row['requests'] == [] when scoring"
          " from samples.",
          task.name,
      )
    evaluated: list[_EvaluatedRow] = []
    for rec in selected_records:
      raw_metadata = rec.get("metadata")
      telemetry = rec.get("telemetry")
      sample_input = rec.get("input")
      if sample_input is None:
        sample_input = []
      if (
          task.sample_input_fn is None
          and isinstance(sample_input, list)
          and all(isinstance(x, dict) for x in sample_input)
      ):
        requests: tasks_base.Requests = sample_input
      else:
        requests = []
      row_dict: dict[str, Any] = {
          "requests": requests,
          "ground_truth": rec.get("ground_truth"),
      }
      user_meta_out: dict[str, Any] | None = None
      if isinstance(raw_metadata, Mapping):
        user_meta_out = dict(raw_metadata)
        row_dict["metadata"] = dict(raw_metadata)
      row = cast(tasks_base.DatasetRow, row_dict)
      prediction: list[Any] = list(rec.get("prediction") or [])
      errors: list[str | None] = list(rec.get("errors") or [])
      outcome: _ConversationOutcome | None = None
      stop_reason = rec.get("stop_reason")
      if isinstance(stop_reason, str):
        driver_error = rec.get("driver_error")
        outcome = _ConversationOutcome(
            stop_reason,
            driver_error if isinstance(driver_error, str) else None,
        )
      if telemetry is not None or outcome is not None:
        row = _with_request_outcomes(row, telemetry, errors, outcome)
      if task.turn_driver is not None and task.sample_input_fn is not None:
        row = _with_sample_input(row, sample_input)
      evaluated.append(
          _EvaluatedRow(
              row,
              prediction,
              errors,
              sample_input,
              user_meta_out,
              telemetry,
              outcome,
          )
      )
    outputs = _sample_outputs(evaluated, effective_task_args)
    for rec, out in zip(selected_records, outputs):
      if rec.get("sample_index") is not None:
        out["sample_index"] = rec["sample_index"]
    return _run_metric_fn(task, evaluated, effective_task_args), outputs

  @classmethod
  def supported_task_ids(cls) -> list[str]:
    reg = tasks_registry.TaskRegistry.global_registry()
    return reg.get_all_tasks()

  @classmethod
  def supported_runners(cls) -> list[str]:
    """Returns a list of all registered custom runners supported by the custom framework."""
    from model_eval.runners import registry as runner_registry  # pylint: disable=g-import-not-at-top

    return runner_registry.get_all_runners()

  @classmethod
  def describe_eval_args(cls) -> list[dict[str, Any]]:
    return introspection.get_fields(cls.evaluate)
