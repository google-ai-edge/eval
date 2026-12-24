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

"""Base definitions for the custom task layer."""

import abc
from collections.abc import Mapping, Sequence
import dataclasses
from typing import Any, Callable, Generic, Iterator, NotRequired, TypeVar, TypedDict

from model_eval import config
from model_eval.api import constants as api_constants

# Type alias for the request payloads of a dataset row: a list of JSON-object
# dictionaries POSTed in order to the target endpoint.
Requests = list[dict[str, Any]]

# Type alias for task-specific key-value arguments forwarded from `--eval-args`
# (merged on top of the runner's `server_args`, e.g. `model_name`).
TaskArgs = dict[str, Any]

# Type alias for the prediction type and ground truth type. They are not
# necessarily the same.
PredictionType = TypeVar("PredictionType")
GroundTruthType = TypeVar("GroundTruthType")


class RequestTelemetry(TypedDict, total=False):
  """Per-request execution telemetry recorded by `CustomFramework`.

  Attributes:
    latency_sec: Client-observed wall-clock seconds spent on the HTTP request
      (including network transport).
  """

  # Client-observed wall-clock seconds spent on the HTTP request.
  latency_sec: float


class DatasetRow(TypedDict, Generic[GroundTruthType]):
  """A dataset row with input requests, ground truth, and optional metadata."""

  requests: Requests
  ground_truth: GroundTruthType
  metadata: NotRequired[dict[str, Any]]


def chat_request(
    messages: list[dict[str, Any]],
    generation_config: config.GenerationConfig | None = None,
    model_name: str | None = None,
) -> dict[str, Any]:
  """Builds an OpenAI-compatible chat completions request body.

  Args:
    messages: OpenAI-style chat messages (`[{"role": ..., "content": ...}]`).
    generation_config: Optional generation parameters (temperature, max tokens,
      stop sequences). Defaults to `GenerationConfig()`.
    model_name: Optional model identifier for the `"model"` request field.
      Defaults to `DEFAULT_MODEL_NAME` when None or empty.

  Returns:
    A JSON-serializable request payload for `v1/chat/completions`.
  """
  cfg = generation_config or config.GenerationConfig()
  return {
      "model": model_name or api_constants.DEFAULT_MODEL_NAME,
      "messages": messages,
      "temperature": cfg.temperature,
      "max_tokens": cfg.max_new_tokens,
      "stop": cfg.stop_sequences or None,
  }


def chat_response_text(response: dict[str, Any] | None) -> str | None:
  """Extracts the assistant reply text from a chat completions response.

  Args:
    response: Decoded JSON response from `v1/chat/completions`, or None if the
      request failed.

  Returns:
    The first choice's message content, or None if `response` is None or does
    not contain `choices[0].message.content`.
  """
  if response is None:
    return None
  try:
    return response["choices"][0]["message"]["content"]
  except (KeyError, IndexError, TypeError):
    return None


def responses_request(
    input_content: str | Sequence[Mapping[str, Any]],
    *,
    model_name: str | None = None,
    instructions: str | None = None,
    previous_response_id: str | None = None,
    generation_config: config.GenerationConfig | None = None,
    reasoning_effort: str | None = None,
    store: bool | None = None,
) -> dict[str, Any]:
  """Builds an OpenAI-compatible Responses API (`v1/responses`) request body.

  Unlike `chat_request`, no generation parameters are sent unless
  `generation_config` is given: stateful servers bind sampling parameters to
  the first turn of a `previous_response_id` chain, so an implicit default on a
  follow-up turn could conflict with the server's model defaults.

  Args:
    input_content: A user prompt string, or a list of Responses API input
      message items (`[{"role": ..., "content": ...}]`).
    model_name: Optional model identifier for the `"model"` field. Omitted when
      None, so follow-up turns inherit the model bound to the chain.
    instructions: Optional system instructions. Omitted when None.
    previous_response_id: Optional ID of the response this turn continues.
      Omitted when None, which starts a new conversation.
    generation_config: Optional generation parameters, sent as `temperature` and
      `max_output_tokens` (`stop_sequences` has no Responses API equivalent and
      is not sent). Omitted when None.
    reasoning_effort: Optional reasoning effort (e.g. `"none"` or `"high"`),
      sent as `{"reasoning": {"effort": ...}}`. Omitted when None.
    store: Optional flag controlling whether the server keeps the response for
      chaining. Omitted when None, which uses the server default.

  Returns:
    A JSON-serializable request payload for `v1/responses`.
  """
  body: dict[str, Any] = {
      "input": (
          input_content
          if isinstance(input_content, str)
          else [dict(item) for item in input_content]
      )
  }
  if model_name is not None:
    body["model"] = model_name
  if instructions is not None:
    body["instructions"] = instructions
  if previous_response_id is not None:
    body["previous_response_id"] = previous_response_id
  if generation_config is not None:
    body["temperature"] = generation_config.temperature
    body["max_output_tokens"] = generation_config.max_new_tokens
  if reasoning_effort is not None:
    body["reasoning"] = {"effort": reasoning_effort}
  if store is not None:
    body["store"] = store
  return body


def responses_output_text(response: Mapping[str, Any] | None) -> str | None:
  """Extracts the assistant reply text from a Responses API response.

  Args:
    response: Decoded JSON response from `v1/responses`, or None if the request
      failed.

  Returns:
    The top-level `output_text` when present, otherwise the concatenation of
    all `output_text` content parts in `output` message items. Returns None if
    `response` is None or contains neither.
  """
  if not isinstance(response, Mapping):
    return None
  output_text = response.get("output_text")
  if isinstance(output_text, str):
    return output_text
  output = response.get("output")
  if not isinstance(output, list):
    return None
  texts = []
  for item in output:
    content = item.get("content") if isinstance(item, Mapping) else None
    if not isinstance(content, list):
      continue
    for part in content:
      if (
          isinstance(part, Mapping)
          and part.get("type") == "output_text"
          and isinstance(part.get("text"), str)
      ):
        texts.append(part["text"])
  return "".join(texts) if texts else None


def response_id(response: Mapping[str, Any] | None) -> str | None:
  """Returns the non-empty string `id` of a response, or None if absent.

  Works for Responses API responses (`resp_...`) as well as other stateful
  endpoints that echo an `id` to chain on, such as AI Edge Gallery's
  `v1/agent_chat` (`agentchat-...`).

  Args:
    response: Decoded JSON response, or None if the request failed.
  """
  if not isinstance(response, Mapping):
    return None
  value = response.get("id")
  return value if isinstance(value, str) and value else None


# Stop reasons recorded for conversations driven by `CustomTask.turn_driver`.
STOP_COMPLETED = "completed"
STOP_MAX_TURNS = "max_turns"
STOP_INCOMPLETE_PREVIOUS_RESPONSE = "incomplete_previous_response"
STOP_HTTP_ERROR = "http_error"
STOP_DRIVER_ERROR = "driver_error"

# Turn cap applied to `CustomTask.turn_driver` conversations unless the task or
# its task args set `max_turns`.
DEFAULT_MAX_TURNS = 100

# Request fields bound by the first turn of a stateful `previous_response_id`
# chain. Stateful servers such as the AI Edge Gallery eval server reject changes
# to them on follow-up turns, so `chain_previous_response_id` drops them.
CHAIN_IMMUTABLE_FIELDS = frozenset({
    "enabled_skills",
    "enabled_tools",
    "instructions",
    "model",
    "seed",
    "temperature",
    "top_k",
    "top_p",
})


@dataclasses.dataclass(frozen=True)
class TurnDecision:
  """The next step of a conversation driven by `CustomTask.turn_driver`.

  Attributes:
    request: JSON body to POST for the next turn, or None to end the
      conversation.
    stop_reason: Why the conversation ends when `request` is None. Defaults to
      `STOP_COMPLETED` when unset. Ignored when `request` is set.
    error: Driver failure that aborts the conversation (e.g. a missing response
      ID or a failed user simulator call). Takes precedence over `request`.
  """

  request: dict[str, Any] | None = None
  stop_reason: str | None = None
  error: str | None = None


# Return type of a turn driver: a request body, a `TurnDecision`, or None to
# end the conversation normally.
TurnResult = dict[str, Any] | TurnDecision | None

# A stateless turn driver called as
# `fn(turn_index, sent_requests, prev_responses, row, task_args)`, where
# `sent_requests` and `prev_responses` hold the requests POSTed so far and their
# decoded responses.
NextRequestFn = Callable[
    [
        int,
        Sequence[dict[str, Any]],
        Sequence[Any],
        DatasetRow[Any],
        TaskArgs,
    ],
    TurnResult,
]


class TurnDriver(abc.ABC):
  """A stateful turn driver with a per-run lifecycle.

  Use instead of a plain `NextRequestFn` when the driver owns resources (e.g.
  an LLM client for a simulated user). `CustomFramework` calls `setup` once per
  task run before any request is sent, so configuration errors fail fast, and
  always calls `teardown` afterwards.
  """

  def setup(self, task_args: TaskArgs) -> None:
    """Prepares the driver for a task run.

    Args:
      task_args: The merged task args of the run (`runner.server_args` beneath
        `--eval-args`).
    """
    del task_args  # Unused by default.

  @abc.abstractmethod
  def next_request(
      self,
      turn_index: int,
      sent_requests: Sequence[dict[str, Any]],
      prev_responses: Sequence[Any],
      row: DatasetRow[Any],
      task_args: TaskArgs,
  ) -> TurnResult:
    """Returns the next turn of a conversation; see `NextRequestFn`."""

  def teardown(self) -> None:
    """Releases resources acquired in `setup`."""


def chain_previous_response_id(
    turn_index: int,
    sent_requests: Sequence[dict[str, Any]],
    prev_responses: Sequence[Any],
    row: DatasetRow[Any],
    task_args: TaskArgs,
) -> TurnResult:
  """Turn driver chaining `row["requests"]` through `previous_response_id`.

  Sends `row["requests"][turn_index]` on each turn. From the second turn on,
  it sets `previous_response_id` to the previous response's `id` and drops
  `CHAIN_IMMUTABLE_FIELDS`, which the server keeps from the first turn. Works
  with `v1/responses` and with stateful endpoints that echo an `id`, such as
  AI Edge Gallery's `v1/agent_chat`.

  Args:
    turn_index: Zero-based index of the turn to send.
    sent_requests: Requests sent so far.
    prev_responses: Decoded responses of the turns sent so far.
    row: The dataset row whose `requests` script the user turns.
    task_args: The merged task args (unused).

  Returns:
    The request for `turn_index`; a `STOP_COMPLETED` decision once all scripted
    turns are sent; a `STOP_INCOMPLETE_PREVIOUS_RESPONSE` decision when the
    previous response is truncated (`"status": "incomplete"`), which stateful
    servers refuse to continue; or an error decision when the previous request
    set `"store": false` (so the server kept no conversation to continue) or
    the previous response has no `id`.
  """
  del task_args  # Unused.
  scripted = row["requests"]
  if turn_index >= len(scripted):
    return TurnDecision(stop_reason=STOP_COMPLETED)
  request = dict(scripted[turn_index])
  if turn_index == 0:
    return request
  if sent_requests[-1].get("store") is False:
    return TurnDecision(
        error=(
            f"Turn {turn_index - 1} set 'store': false, so there is no stored"
            " response to chain on."
        )
    )
  previous = prev_responses[-1]
  if isinstance(previous, Mapping) and previous.get("status") == "incomplete":
    return TurnDecision(stop_reason=STOP_INCOMPLETE_PREVIOUS_RESPONSE)
  previous_id = response_id(previous)
  if previous_id is None:
    return TurnDecision(
        error=f"Response to turn {turn_index - 1} has no 'id' to chain on."
    )
  for field in CHAIN_IMMUTABLE_FIELDS:
    request.pop(field, None)
  request["previous_response_id"] = previous_id
  return request


def append_chat_history(
    turn_index: int,
    sent_requests: Sequence[dict[str, Any]],
    prev_responses: Sequence[Any],
    row: DatasetRow[Any],
    task_args: TaskArgs,
) -> TurnResult:
  """Turn driver replaying a conversation on stateless `v1/chat/completions`.

  Sends `row["requests"][turn_index]` on each turn. From the second turn on,
  its `messages` are prefixed with the previous request's full `messages` and
  the previous assistant reply, so leading system messages and any prefilled
  history in the first request are kept.

  Args:
    turn_index: Zero-based index of the turn to send.
    sent_requests: Requests sent so far.
    prev_responses: Decoded responses of the turns sent so far.
    row: The dataset row whose `requests` script the user turns.
    task_args: The merged task args (unused).

  Returns:
    The request for `turn_index`; a `STOP_COMPLETED` decision once all scripted
    turns are sent; or an error decision when the previous response has no
    assistant message content.
  """
  del task_args  # Unused.
  scripted = row["requests"]
  if turn_index >= len(scripted):
    return TurnDecision(stop_reason=STOP_COMPLETED)
  request = dict(scripted[turn_index])
  if turn_index == 0:
    return request
  previous_text = chat_response_text(prev_responses[-1])
  if previous_text is None:
    return TurnDecision(
        error=f"Response to turn {turn_index - 1} has no assistant content."
    )
  request["messages"] = [
      *sent_requests[-1].get("messages", []),
      {"role": "assistant", "content": previous_text},
      *request.get("messages", []),
  ]
  return request


@dataclasses.dataclass
class CustomTask(Generic[PredictionType, GroundTruthType]):
  """Definition of a custom evaluation task.

  Attributes:
    name: Unique string identifier for the custom task.
    endpoint: Server path (joined to the runner's `server_url`) that each row's
      `requests` are POSTed to, e.g. `"v1/chat/completions"` or
      `"v1/embeddings"`. Leading and trailing slashes are stripped.
    dataset: Local file path (.jsonl/.csv) or a callable `dataset(task_args)`
      returning an iterator of DatasetRow representing the dataset rows.
      `task_args` holds the runner's `server_args` (e.g. `model_name` from
      `--runner-args` for `http-server`) merged with the task-specific
      `--eval-args` entries; `--eval-args` win on key collisions.
    metric_fn: A function `metric_fn(preds, gts, rows, task_args)` for computing
      evaluation metrics. Takes three parallel iterators of equal length—the
      generated predictions (each a list of per-request responses for that row),
      the expected ground truths, and the corresponding full DatasetRow objects,
      in matching order—followed by the merged `task_args` dictionary
      (`runner.server_args` beneath `--eval-args`). Each row's
      `metadata["telemetry"]` holds a list of per-request `RequestTelemetry`
      dicts (`{"latency_sec": ...}`, or `None` for requests skipped after an
      earlier failure), and `metadata["errors"]` the per-request errors (`None`
      on success). `metric_fn` should not rely on `row["requests"]` when the
      task sets `sample_input_fn` (they are `[]` under `--score-from-samples`);
      per-row context a metric needs belongs in `row["metadata"]` (set by
      `dataset`) or `ground_truth`. Returns a dictionary mapping metric names to
      their computed values.
    sample_input_fn: Optional summary of a row's input for the per-sample
      outputs. When set, `sample_input_fn(row)` is recorded as the sample's
      `"input"` instead of the full `row["requests"]`; useful when requests
      embed large payloads such as base64 audio or images. With
      `--score-from-samples`, `row["requests"]` is always `[]` for such tasks
      because the original requests are not persisted.
    turn_driver: Optional `NextRequestFn` or `TurnDriver` that builds each turn
      of a multi-turn conversation from the previous responses, e.g.
      `chain_previous_response_id` or a simulated user. When set, the requests
      actually sent replace `row["requests"]` in the rows seen by
      `sample_input_fn` and `metric_fn`; each row's metadata also holds
      `"stop_reason"` (a `STOP_*` constant or a driver-supplied
      `TurnDecision.stop_reason`), `"driver_error"` when the driver failed, and,
      when `sample_input_fn` is set, `"sample_input"` (its result, so metrics
      can read the user turns in both inline and `--score-from-samples` runs);
      and the conversation stops at the first failed request. When None,
      `row["requests"]` are sent as is.
    max_turns: Optional cap on the number of turns sent per row by
      `turn_driver`, overridable by the `max_turns` task arg. Defaults to
      `DEFAULT_MAX_TURNS`. At the cap, the driver is asked once more so a
      conversation it ends right there counts as completed; that request is
      never sent.
  """

  name: str
  endpoint: str
  dataset: str | Callable[[TaskArgs], Iterator[DatasetRow[GroundTruthType]]]
  metric_fn: Callable[
      [
          Iterator[PredictionType],
          Iterator[GroundTruthType],
          Iterator[DatasetRow[GroundTruthType]],
          TaskArgs,
      ],
      dict[str, Any],
  ]
  sample_input_fn: Callable[[DatasetRow[GroundTruthType]], Any] | None = None
  turn_driver: NextRequestFn | TurnDriver | None = None
  max_turns: int | None = None

  def __post_init__(self) -> None:
    path = self.endpoint.strip("/") if isinstance(self.endpoint, str) else ""
    if not path:
      raise ValueError(
          "CustomTask.endpoint must be a non-empty path; got"
          f" {self.endpoint!r}."
      )
    self.endpoint = path
    if self.max_turns is not None and (
        isinstance(self.max_turns, bool)
        or not isinstance(self.max_turns, int)
        or self.max_turns <= 0
    ):
      raise ValueError(
          "CustomTask.max_turns must be a positive integer; got"
          f" {self.max_turns!r}."
      )
    if isinstance(self.turn_driver, type):
      raise TypeError(
          "CustomTask.turn_driver must be a function or a TurnDriver instance;"
          f" got the class {self.turn_driver.__name__} (instantiate it)."
      )
    if not (
        self.turn_driver is None
        or isinstance(self.turn_driver, TurnDriver)
        or callable(self.turn_driver)
    ):
      raise TypeError(
          "CustomTask.turn_driver must be a callable or a TurnDriver; got"
          f" {type(self.turn_driver).__name__}."
      )
