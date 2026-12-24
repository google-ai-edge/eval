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

"""Export custom task layer modules."""

from model_eval.custom_tasks import base
from model_eval.custom_tasks import registry

Requests = base.Requests
RequestTelemetry = base.RequestTelemetry
TaskArgs = base.TaskArgs
CustomTask = base.CustomTask
DatasetRow = base.DatasetRow
NextRequestFn = base.NextRequestFn
TurnDecision = base.TurnDecision
TurnDriver = base.TurnDriver
TurnResult = base.TurnResult
CHAIN_IMMUTABLE_FIELDS = base.CHAIN_IMMUTABLE_FIELDS
DEFAULT_MAX_TURNS = base.DEFAULT_MAX_TURNS
STOP_COMPLETED = base.STOP_COMPLETED
STOP_DRIVER_ERROR = base.STOP_DRIVER_ERROR
STOP_HTTP_ERROR = base.STOP_HTTP_ERROR
STOP_INCOMPLETE_PREVIOUS_RESPONSE = base.STOP_INCOMPLETE_PREVIOUS_RESPONSE
STOP_MAX_TURNS = base.STOP_MAX_TURNS
append_chat_history = base.append_chat_history
chain_previous_response_id = base.chain_previous_response_id
chat_request = base.chat_request
chat_response_text = base.chat_response_text
response_id = base.response_id
responses_output_text = base.responses_output_text
responses_request = base.responses_request
TaskRegistry = registry.TaskRegistry

__all__ = [
    "Requests",
    "RequestTelemetry",
    "TaskArgs",
    "CustomTask",
    "DatasetRow",
    "NextRequestFn",
    "TurnDecision",
    "TurnDriver",
    "TurnResult",
    "CHAIN_IMMUTABLE_FIELDS",
    "DEFAULT_MAX_TURNS",
    "STOP_COMPLETED",
    "STOP_DRIVER_ERROR",
    "STOP_HTTP_ERROR",
    "STOP_INCOMPLETE_PREVIOUS_RESPONSE",
    "STOP_MAX_TURNS",
    "append_chat_history",
    "chain_previous_response_id",
    "chat_request",
    "chat_response_text",
    "response_id",
    "responses_output_text",
    "responses_request",
    "TaskRegistry",
]
