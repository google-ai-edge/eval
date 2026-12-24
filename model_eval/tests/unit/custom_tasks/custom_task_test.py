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

"""Unit tests for CustomTask definitions."""

from absl.testing import absltest
from model_eval import config
from model_eval import custom_tasks as tasks


class CustomTaskTest(absltest.TestCase):

  def test_construction(self):
    def dummy_metric(preds, gts, rows, task_args):
      del preds, gts, rows, task_args
      return {"val": 1.0}

    task = tasks.CustomTask(
        name="t1",
        endpoint="/v1/chat/completions/",
        dataset="f.jsonl",
        metric_fn=dummy_metric,
    )
    self.assertEqual(task.name, "t1")
    self.assertEqual(task.endpoint, "v1/chat/completions")
    self.assertEqual(task.dataset, "f.jsonl")
    self.assertIs(task.metric_fn, dummy_metric)
    self.assertIsNone(task.sample_input_fn)

    def summarise(row):
      return row["ground_truth"]

    task = tasks.CustomTask(
        name="t2",
        endpoint="v1/chat/completions",
        dataset="f.jsonl",
        metric_fn=dummy_metric,
        sample_input_fn=summarise,
    )
    self.assertIs(task.sample_input_fn, summarise)

  def test_rejects_empty_endpoint(self):
    for bad in ("", "/", "///"):
      with self.subTest(endpoint=bad):
        with self.assertRaisesRegex(
            ValueError, "CustomTask.endpoint must be a non-empty path"
        ):
          tasks.CustomTask(
              name="t1",
              endpoint=bad,
              dataset="f.jsonl",
              metric_fn=lambda p, g, r, a: {},
          )

  def test_requests_alias_and_dataset_row_metadata(self):
    reqs: tasks.Requests = [
        {"op": "index", "video_path": "v.mp4"},
        {"op": "query", "query": "hello"},
    ]
    row_without_metadata: tasks.DatasetRow[int] = {
        "requests": reqs,
        "ground_truth": 1,
    }
    self.assertNotIn("metadata", row_without_metadata)

    row_with_metadata: tasks.DatasetRow[int] = {
        "requests": reqs,
        "ground_truth": 1,
        "metadata": {"source": "test_data"},
    }
    self.assertIn("metadata", row_with_metadata)
    self.assertEqual(row_with_metadata["metadata"]["source"], "test_data")

    telemetry_entry: tasks.RequestTelemetry = {"latency_sec": 0.25}
    self.assertEqual(telemetry_entry["latency_sec"], 0.25)

  def test_chat_request_defaults_and_custom_config(self):
    messages = [{"role": "user", "content": "hello"}]
    self.assertEqual(
        tasks.chat_request(messages),
        {
            "model": "default_model",
            "messages": messages,
            "temperature": 1.0,
            "max_tokens": 256,
            "stop": None,
        },
    )
    cfg = config.GenerationConfig(
        temperature=0.2, max_new_tokens=64, stop_sequences=["\n", "END"]
    )
    self.assertEqual(
        tasks.chat_request(messages, cfg, model_name="gemma-4-E2B-it"),
        {
            "model": "gemma-4-E2B-it",
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": 64,
            "stop": ["\n", "END"],
        },
    )

  def test_chat_response_text_extracts_content_or_returns_none(self):
    self.assertEqual(
        tasks.chat_response_text(
            {"choices": [{"message": {"content": "generated text"}}]}
        ),
        "generated text",
    )
    self.assertIsNone(tasks.chat_response_text(None))
    for malformed in (
        {},
        {"choices": []},
        {"choices": [{}]},
        {"choices": None},
    ):
      with self.subTest(response=str(malformed)):
        self.assertIsNone(tasks.chat_response_text(malformed))

  def test_rejects_non_positive_or_non_integer_max_turns(self):
    for bad in (0, -1, True, 2.5, "3"):
      with self.subTest(max_turns=bad):
        with self.assertRaisesRegex(
            ValueError, "CustomTask.max_turns must be a positive integer"
        ):
          tasks.CustomTask(
              name="t1",
              endpoint="v1/responses",
              dataset="f.jsonl",
              metric_fn=lambda p, g, r, a: {},
              turn_driver=tasks.chain_previous_response_id,
              max_turns=bad,
          )

  def test_rejects_invalid_turn_driver(self):
    with self.assertRaisesRegex(
        TypeError, "CustomTask.turn_driver must be a callable or a TurnDriver"
    ):
      tasks.CustomTask(
          name="t1",
          endpoint="v1/responses",
          dataset="f.jsonl",
          metric_fn=lambda p, g, r, a: {},
          turn_driver="chain_previous_response_id",
      )

  def test_rejects_uninstantiated_turn_driver_class(self):
    class ScriptedDriver(tasks.TurnDriver):

      def next_request(self, turn_index, sent, prev, row, task_args):
        return None

    with self.assertRaisesRegex(TypeError, "got the class ScriptedDriver"):
      tasks.CustomTask(
          name="t1",
          endpoint="v1/responses",
          dataset="f.jsonl",
          metric_fn=lambda p, g, r, a: {},
          turn_driver=ScriptedDriver,
      )
    task = tasks.CustomTask(
        name="t1",
        endpoint="v1/responses",
        dataset="f.jsonl",
        metric_fn=lambda p, g, r, a: {},
        turn_driver=ScriptedDriver(),
    )
    self.assertIsInstance(task.turn_driver, ScriptedDriver)

  def test_responses_request_omits_unset_fields(self):
    self.assertEqual(tasks.responses_request("hello"), {"input": "hello"})
    items = [{"role": "user", "content": "hi"}]
    body = tasks.responses_request(
        items,
        model_name="gemma",
        instructions="Be brief.",
        previous_response_id="resp_1",
        generation_config=config.GenerationConfig(
            temperature=0.0, max_new_tokens=32
        ),
        reasoning_effort="none",
        store=False,
    )
    self.assertEqual(
        body,
        {
            "input": items,
            "model": "gemma",
            "instructions": "Be brief.",
            "previous_response_id": "resp_1",
            "temperature": 0.0,
            "max_output_tokens": 32,
            "reasoning": {"effort": "none"},
            "store": False,
        },
    )
    self.assertIsNot(body["input"][0], items[0])

  def test_responses_output_text_prefers_top_level_then_output_parts(self):
    self.assertEqual(
        tasks.responses_output_text({"output_text": "top", "output": []}),
        "top",
    )
    self.assertEqual(
        tasks.responses_output_text({
            "output": [
                {
                    "content": [
                        {"type": "output_text", "text": "Hello "},
                        {"type": "refusal", "text": "ignored"},
                    ]
                },
                {"content": [{"type": "output_text", "text": "world"}]},
            ]
        }),
        "Hello world",
    )
    for malformed in (None, {}, {"output": []}, {"output": [{}]}):
      with self.subTest(response=str(malformed)):
        self.assertIsNone(tasks.responses_output_text(malformed))

  def test_response_id_returns_non_empty_string_id_or_none(self):
    self.assertEqual(tasks.response_id({"id": "resp_1"}), "resp_1")
    for no_id in (None, {}, {"id": ""}, {"id": 7}):
      with self.subTest(response=str(no_id)):
        self.assertIsNone(tasks.response_id(no_id))

  def test_chain_previous_response_id_strips_immutable_fields(self):
    fixed = {field: "turn-1 value" for field in tasks.CHAIN_IMMUTABLE_FIELDS}
    row = {
        "requests": [
            {**fixed, "input": "a"},
            {**fixed, "input": "b", "max_output_tokens": 16},
        ],
        "ground_truth": None,
    }
    first = tasks.chain_previous_response_id(0, (), (), row, {})
    self.assertEqual(first, row["requests"][0])
    self.assertIsNot(first, row["requests"][0])

    second = tasks.chain_previous_response_id(
        1, (first,), ({"id": "resp_1", "status": "completed"},), row, {}
    )
    self.assertEqual(
        second,
        {
            "input": "b",
            "max_output_tokens": 16,
            "previous_response_id": "resp_1",
        },
    )
    # The dataset row is untouched.
    self.assertTrue(tasks.CHAIN_IMMUTABLE_FIELDS <= row["requests"][1].keys())

    self.assertEqual(
        tasks.chain_previous_response_id(
            2, (first, second), ({"id": "r1"}, {"id": "r2"}), row, {}
        ),
        tasks.TurnDecision(stop_reason=tasks.STOP_COMPLETED),
    )

  def test_chain_previous_response_id_keeps_agent_chat_per_turn_fields(self):
    turn = {
        "op": "execute",
        "model": "gemma",
        "enabled_skills": ["qrcode"],
        "enabled_tools": ["load_skill"],
        "messages": [{"role": "user", "content": "hi"}],
        "store": True,
        "reasoning_effort": "none",
        "max_completion_tokens": 64,
    }
    row = {"requests": [turn, turn], "ground_truth": None}
    second = tasks.chain_previous_response_id(
        1, (turn,), ({"id": "agentchat-1", "content": "ok"},), row, {}
    )
    self.assertEqual(
        second,
        {
            "op": "execute",
            "messages": [{"role": "user", "content": "hi"}],
            "store": True,
            "reasoning_effort": "none",
            "max_completion_tokens": 64,
            "previous_response_id": "agentchat-1",
        },
    )

  def test_chain_previous_response_id_stops_when_chain_cannot_continue(self):
    row = {
        "requests": [{"input": "a"}, {"input": "b"}],
        "ground_truth": None,
    }
    first = {"input": "a"}
    self.assertEqual(
        tasks.chain_previous_response_id(
            1, (first,), ({"id": "r1", "status": "incomplete"},), row, {}
        ),
        tasks.TurnDecision(stop_reason=tasks.STOP_INCOMPLETE_PREVIOUS_RESPONSE),
    )
    missing_id = tasks.chain_previous_response_id(
        1, (first,), ({"output_text": "no id"},), row, {}
    )
    self.assertIsInstance(missing_id, tasks.TurnDecision)
    self.assertRegex(missing_id.error, "Response to turn 0 has no 'id'")
    unstored = tasks.chain_previous_response_id(
        1, ({"input": "a", "store": False},), ({"id": "r1"},), row, {}
    )
    self.assertIsInstance(unstored, tasks.TurnDecision)
    self.assertRegex(unstored.error, "Turn 0 set 'store': false")

  def test_append_chat_history_keeps_full_previous_messages(self):
    system = {"role": "system", "content": "Be brief."}
    first_user = {"role": "user", "content": "a"}
    row = {
        "requests": [
            {"model": "m", "messages": [system, first_user]},
            {"model": "m", "messages": [{"role": "user", "content": "b"}]},
        ],
        "ground_truth": None,
    }
    first = tasks.append_chat_history(0, (), (), row, {})
    self.assertEqual(first, row["requests"][0])

    reply = {"choices": [{"message": {"content": "A"}}]}
    second = tasks.append_chat_history(1, (first,), (reply,), row, {})
    self.assertEqual(
        second["messages"],
        [
            system,
            first_user,
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": "b"},
        ],
    )
    self.assertLen(row["requests"][1]["messages"], 1)

    self.assertEqual(
        tasks.append_chat_history(2, (first, second), (reply, reply), row, {}),
        tasks.TurnDecision(stop_reason=tasks.STOP_COMPLETED),
    )
    no_content = tasks.append_chat_history(1, (first,), ({},), row, {})
    self.assertRegex(no_content.error, "Response to turn 0 has no assistant")


if __name__ == "__main__":
  absltest.main()
