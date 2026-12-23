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

"""Unit tests for CustomFramework."""

import json
from typing import Any
from unittest import mock

from absl.testing import absltest
from model_eval import custom_tasks as tasks
from model_eval.frameworks import custom
from model_eval.runners import base as runners_base
from model_eval.runners import http_server
import httpx


class CustomFrameworkTest(absltest.TestCase):

  def test_apply_samples(self):
    rows = [{"id": i} for i in range(5)]
    res_dict = list(custom._apply_samples(rows, {"foo": "1-3"}, "foo"))
    self.assertEqual(res_dict, [{"id": 1}, {"id": 2}, {"id": 3}])

    res_list = list(custom._apply_samples(rows, [0, 4], "foo"))
    self.assertEqual(res_list, [{"id": 0}, {"id": 4}])

  def test_evaluate_raises_value_error_on_both_sample_range_and_samples(self):
    task = tasks.CustomTask(
        name="foo",
        endpoint="op",
        dataset=lambda _: iter([]),
        metric_fn=lambda p, g, r, a: {},
    )
    registry = mock.MagicMock()
    registry.get_task.return_value = task
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ):
      with self.assertRaisesRegex(
          ValueError,
          "Only one of 'sample_range' or 'samples' can be set, not both.",
      ):
        custom.CustomFramework().evaluate(
            _runner(),
            tasks=["foo"],
            sample_range=(0, 10),
            eval_args={"samples": "0-5"},
        )

  def test_run_task_raises_value_error_on_both_sample_range_and_samples(self):
    framework = custom.CustomFramework()
    with self.assertRaisesRegex(
        ValueError,
        "Only one of 'sample_range' or 'samples' can be set, not both.",
    ):
      framework._run_task(
          _runner(),
          tasks.CustomTask(
              name="t",
              endpoint="op",
              dataset=lambda _: iter([]),
              metric_fn=lambda p, g, r, a: {},
          ),
          mock.MagicMock(),
          sample_range=(0, 10),
          samples="0-5",
      )

  def test_evaluate_conflicts(self):
    framework = custom.CustomFramework()
    with self.assertRaisesRegex(
        ValueError, "--batch-size conflicts with 'batch_size' in --eval-args"
    ):
      framework.evaluate(
          _runner(),
          ["foo"],
          batch_size=2,
          eval_args={"batch_size": 2},
      )

  def test_describe_eval_args(self):
    fields = custom.CustomFramework.describe_eval_args()
    self.assertIsInstance(fields, list)
    for field in fields:
      self.assertIn("name", field)

  @mock.patch("model_eval.runners.registry.get_all_runners")
  def test_supported_runners(self, mock_get_all_runners):
    mock_get_all_runners.return_value = ["runner1", "runner2"]
    runners = custom.CustomFramework.supported_runners()
    self.assertEqual(runners, ["runner1", "runner2"])

  def test_run_task_posts_each_request_to_endpoint(self):
    runner = _runner()
    rows = [
        {"requests": [{"op": "a"}, {"op": "b"}], "ground_truth": 1},
        {"requests": [{"op": "c"}], "ground_truth": 2},
    ]
    seen = []

    def handler(request):
      seen.append((str(request.url), json.loads(request.content)))
      return httpx.Response(200, json={"echo": json.loads(request.content)})

    captured = {}

    def metric_fn(preds, gts, rs, task_args):
      del task_args
      captured["preds"] = list(preds)
      captured["gts"] = list(gts)
      captured["rows"] = list(rs)
      return {"n": float(len(captured["preds"]))}

    task = tasks.CustomTask(
        name="endpoint",
        endpoint="op",
        dataset=lambda _: iter(rows),
        metric_fn=metric_fn,
    )
    framework = custom.CustomFramework()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
      result, samples = framework._run_task(runner, task, client)

    self.assertEqual(
        seen,
        [
            ("http://dummy/op", {"op": "a"}),
            ("http://dummy/op", {"op": "b"}),
            ("http://dummy/op", {"op": "c"}),
        ],
    )
    expected_preds = [
        [{"echo": {"op": "a"}}, {"echo": {"op": "b"}}],
        [{"echo": {"op": "c"}}],
    ]
    self.assertEqual(result, {"n": 2.0})
    self.assertEqual(captured["preds"], expected_preds)
    self.assertEqual(captured["gts"], [1, 2])
    # Rows reach metric_fn with per-request telemetry in their metadata; the
    # dataset's own row objects are left untouched.
    self.assertNotIn("metadata", rows[0])
    for captured_row, row in zip(captured["rows"], rows):
      self.assertEqual(captured_row["requests"], row["requests"])
      self.assertEqual(captured_row["ground_truth"], row["ground_truth"])
      telemetry = captured_row["metadata"]["telemetry"]
      self.assertLen(telemetry, len(row["requests"]))
      for entry in telemetry:
        self.assertIsNotNone(entry)
        self.assertGreaterEqual(entry["latency_sec"], 0.0)
      self.assertEqual(
          captured_row["metadata"]["errors"], [None] * len(row["requests"])
      )
      self.assertNotIn("stop_reason", captured_row["metadata"])
    self.assertEqual(
        samples,
        [
            {
                "input": rows[0]["requests"],
                "prediction": expected_preds[0],
                "errors": [None, None],
                "telemetry": captured["rows"][0]["metadata"]["telemetry"],
                "ground_truth": 1,
            },
            {
                "input": rows[1]["requests"],
                "prediction": expected_preds[1],
                "errors": [None],
                "telemetry": captured["rows"][1]["metadata"]["telemetry"],
                "ground_truth": 2,
            },
        ],
    )

  def test_run_task_uses_sample_input_fn_and_passes_task_args_to_metric_fn(
      self,
  ):
    rows = [
        {
            "requests": [{"op": "a", "audio": "<large base64 blob>"}],
            "ground_truth": "x",
            "metadata": {"id": "utt-1"},
        },
    ]
    captured = {}

    def metric_fn(preds, gts, rs, task_args):
      del gts
      captured["rows"] = list(rs)
      captured["task_args"] = task_args
      return {"n": float(len(list(preds)))}

    task = tasks.CustomTask(
        name="summarised",
        endpoint="op",
        dataset=lambda _: iter(rows),
        metric_fn=metric_fn,
        sample_input_fn=lambda row: {
            "id": row["metadata"]["id"],
            "op": row["requests"][0]["op"],
        },
    )
    framework = custom.CustomFramework()
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"ok": True})
        )
    ) as client:
      _, samples = framework._run_task(
          _runner(server_args={"model_name": "gemma"}),
          task,
          client,
          task_args={"manifest_dir": "/tmp/m"},
      )
    # The sample input is the summary, not the request payloads.
    self.assertEqual(samples[0]["input"], {"id": "utt-1", "op": "a"})
    # Existing metadata is preserved alongside the injected telemetry.
    self.assertEqual(captured["rows"][0]["metadata"]["id"], "utt-1")
    self.assertLen(captured["rows"][0]["metadata"]["telemetry"], 1)
    self.assertGreaterEqual(
        captured["rows"][0]["metadata"]["telemetry"][0]["latency_sec"], 0.0
    )
    # metric_fn receives the same merged args as the dataset, and the merged
    # args are persisted on the sample record.
    expected_args = {"model_name": "gemma", "manifest_dir": "/tmp/m"}
    self.assertEqual(captured["task_args"], expected_args)
    self.assertEqual(samples[0]["task_args"], expected_args)

  def test_post_all_records_failures_and_skips_the_rest(self):
    def handler(request):
      op = json.loads(request.content)["op"]
      if op == "http_error":
        return httpx.Response(409, text="busy")
      if op == "not_json":
        return httpx.Response(200, text="not json")
      if op == "network":
        raise httpx.ConnectError("refused", request=request)
      return httpx.Response(200, json={"ok": op})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
      for failing, error_pattern in (
          ("http_error", r"^HTTP 409: busy$"),
          ("not_json", r"^JSONDecodeError: "),
          ("network", r"^ConnectError: refused$"),
      ):
        with self.subTest(failing=failing):
          responses, errors, telemetry = custom._post_all(
              client,
              "http://dummy/op",
              [{"op": "first"}, {"op": failing}, {"op": "after"}],
          )
          self.assertEqual(responses, [{"ok": "first"}, None, None])
          self.assertIsNone(errors[0])
          self.assertRegex(errors[1], error_pattern)
          self.assertEqual(errors[2], "skipped: an earlier request failed")
          # Attempted requests record telemetry, even when they fail; skipped
          # ones have None.
          self.assertIsNotNone(telemetry[0])
          self.assertGreaterEqual(telemetry[0]["latency_sec"], 0.0)
          self.assertIsNotNone(telemetry[1])
          self.assertGreaterEqual(telemetry[1]["latency_sec"], 0.0)
          self.assertIsNone(telemetry[2])

  def test_evaluate_uses_runner_timeout(self):
    task = tasks.CustomTask(
        name="timeout",
        endpoint="op",
        dataset=lambda _: iter([]),
        metric_fn=lambda p, g, r, a: {},
    )
    registry = mock.MagicMock()
    registry.get_task.return_value = task
    for runner_timeout, expected in ((None, 120.0), (1800.0, 1800.0)):
      with self.subTest(runner_timeout=runner_timeout):
        with mock.patch.object(
            custom.tasks_registry.TaskRegistry,
            "global_registry",
            return_value=registry,
        ), mock.patch.object(custom.httpx, "Client") as mock_client:
          custom.CustomFramework().evaluate(
              _runner(request_timeout_sec=runner_timeout),
              ["timeout"],
          )
        mock_client.assert_called_once_with(timeout=expected)

  def test_evaluate_passes_unconsumed_eval_args_and_server_args_to_task(self):
    rows = [{"requests": [], "ground_truth": 1}]
    dataset = mock.MagicMock(side_effect=lambda _: iter(rows))
    task = tasks.CustomTask(
        name="with_args",
        endpoint="/op/",
        dataset=dataset,
        metric_fn=lambda p, g, r, a: {"n": float(len(list(p)))},
    )
    registry = mock.MagicMock()
    registry.get_task.return_value = task
    framework = custom.CustomFramework()
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ):
      res = framework.evaluate(
          _runner(
              server_args={"model_name": "gemma", "window_duration": 1},
          ),
          ["with_args"],
          eval_args={
              "samples": "0",
              "window_duration": 6,
              "audio": False,
          },
      )
    # Runner server_args are merged beneath eval args; eval args win.
    dataset.assert_called_once_with(
        {"model_name": "gemma", "window_duration": 6, "audio": False}
    )
    self.assertEqual(res.aggregated_metrics["with_args"], {"n": 1.0})

  def test_inference_only_skips_metric_fn_and_keeps_metadata(self):
    rows = [
        {"requests": [{"op": "a"}], "ground_truth": 1, "metadata": {"i": 0}},
        {"requests": [{"op": "b"}], "ground_truth": 2, "metadata": {"i": 1}},
    ]
    metric_fn = mock.MagicMock(return_value={"n": 2.0})
    task = tasks.CustomTask(
        name="stage",
        endpoint="op",
        dataset=lambda _: iter(rows),
        metric_fn=metric_fn,
    )
    registry = mock.MagicMock()
    registry.get_task.return_value = task

    def handler(request):
      return httpx.Response(200, json={"echo": json.loads(request.content)})

    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ), mock.patch.object(
        custom.httpx,
        "Client",
        return_value=httpx.Client(transport=httpx.MockTransport(handler)),
    ):
      res = custom.CustomFramework().evaluate(
          _runner(),
          ["stage"],
          eval_args={"inference_only": True},
      )
    metric_fn.assert_not_called()
    self.assertEqual(res.aggregated_metrics["stage"], {})
    samples = res.per_sample_outputs["stage"]
    self.assertLen(samples, 2)
    self.assertEqual(samples[0]["prediction"], [{"echo": {"op": "a"}}])
    self.assertEqual(samples[0]["metadata"], {"i": 0})

  def test_from_samples_scores_without_runner_and_overrides_task_args(self):
    path = self.create_tempfile().full_path
    records = [
        {
            "task": "stage",
            "sample_index": i,
            "input": [{"op": "x"}],
            "prediction": [{"v": i}],
            "errors": [None],
            "ground_truth": i,
            "metadata": {"i": i},
            "task_args": {"metrics": "latency", "k": 1},
        }
        for i in range(3)
    ]
    with open(path, "w") as f:
      for rec in records:
        f.write(json.dumps(rec) + "\n")
    captured: dict[str, Any] = {}

    def metric_fn(preds, gts, rs, task_args):
      captured["preds"] = list(preds)
      captured["gts"] = list(gts)
      captured["rows"] = list(rs)
      captured["task_args"] = task_args
      return {"n": float(len(captured["preds"]))}

    dataset = mock.MagicMock()
    task = tasks.CustomTask(
        name="stage", endpoint="op", dataset=dataset, metric_fn=metric_fn
    )
    registry = mock.MagicMock()
    registry.get_task.return_value = task
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ):
      res = custom.CustomFramework().evaluate(
          None,
          ["stage"],
          sample_range=(1, 2),
          eval_args={"score_from_samples": path, "metrics": "latency+wer"},
      )
    dataset.assert_not_called()  # No inference: the dataset is never built.
    self.assertEqual(res.aggregated_metrics["stage"], {"n": 2.0})
    self.assertEqual(res.metadata, {"score_from_samples": path})
    self.assertEqual(captured["preds"], [[{"v": 1}], [{"v": 2}]])
    self.assertEqual(captured["gts"], [1, 2])
    # Eval args given at scoring time override the saved task args.
    self.assertEqual(
        captured["task_args"], {"metrics": "latency+wer", "k": 1}
    )
    row = captured["rows"][0]
    self.assertEqual(row["requests"], [{"op": "x"}])
    # Row metadata is passed through untouched (no task_args injected).
    self.assertEqual(row["metadata"], {"i": 1})
    self.assertEqual(res.per_sample_outputs["stage"][0]["metadata"], {"i": 1})
    self.assertEqual(
        res.per_sample_outputs["stage"][0]["task_args"],
        {"metrics": "latency+wer", "k": 1},
    )
    # Original sample_index from the input file is preserved in output samples.
    self.assertEqual(
        [s["sample_index"] for s in res.per_sample_outputs["stage"]], [1, 2]
    )

  def test_staged_round_trip_preserves_task_args_telemetry_and_clean_metadata(
      self,
  ):
    rows = [
        {
            "requests": [{"op": "ok"}, {"op": "fail"}, {"op": "after"}],
            "ground_truth": "gt-0",
        },
        {
            "requests": [{"op": "ok"}],
            "ground_truth": "gt-1",
            "metadata": {"utt_id": "u1"},
        },
    ]

    def handler(request):
      body = json.loads(request.content)
      if body["op"] == "fail":
        return httpx.Response(500, text="boom")
      return httpx.Response(200, json={"echo": body["op"]})

    stage2_captured: dict[str, Any] = {}

    def metric_fn(preds, gts, rs, task_args):
      stage2_captured["preds"] = list(preds)
      stage2_captured["gts"] = list(gts)
      stage2_captured["rows"] = list(rs)
      stage2_captured["task_args"] = dict(task_args)
      return {"count": float(len(stage2_captured["preds"])), "mode": "scored"}

    task = tasks.CustomTask(
        name="roundtrip",
        endpoint="op",
        dataset=lambda _: iter(rows),
        metric_fn=metric_fn,
        sample_input_fn=lambda row: [r["op"] for r in row["requests"]],
    )
    registry = mock.MagicMock()
    registry.get_task.return_value = task
    framework = custom.CustomFramework()
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ), mock.patch.object(
        custom.httpx,
        "Client",
        return_value=httpx.Client(transport=httpx.MockTransport(handler)),
    ):
      stage1 = framework.evaluate(
          _runner(server_args={"model_name": "gemma", "split": "train"}),
          ["roundtrip"],
          eval_args={"inference_only": True, "split": "dev"},
      )

    self.assertEqual(stage1.aggregated_metrics["roundtrip"], {})
    stage1_samples = stage1.per_sample_outputs["roundtrip"]
    self.assertLen(stage1_samples, 2)
    self.assertNotIn("metadata", stage1_samples[0])
    self.assertEqual(stage1_samples[1]["metadata"], {"utt_id": "u1"})
    self.assertEqual(
        stage1_samples[0]["task_args"],
        {"model_name": "gemma", "split": "dev"},
    )

    # Persist the inference samples in the exact format EvalPipeline writes.
    samples_path = self.create_tempfile().full_path
    with open(samples_path, "w", encoding="utf-8") as f:
      for idx, sample in enumerate(stage1_samples):
        f.write(
            json.dumps({"task": "roundtrip", "sample_index": idx, **sample})
            + "\n"
        )

    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ), self.assertLogs(level="INFO") as logs:
      stage2 = framework.evaluate(
          None,
          ["roundtrip"],
          eval_args={
              "score_from_samples": samples_path,
              "manifest_dir": "/tmp/out",
          },
      )
    # Tasks with sample_input_fn are told once that requests are unavailable.
    self.assertLen(
        [m for m in logs.output if "row['requests'] == []" in m], 1
    )

    self.assertEqual(
        stage2.aggregated_metrics["roundtrip"],
        {"count": 2.0, "mode": "scored"},
    )
    # Saved server_args + eval_args survive re-scoring under new overrides.
    expected_args = {
        "model_name": "gemma",
        "split": "dev",
        "manifest_dir": "/tmp/out",
    }
    self.assertEqual(stage2_captured["task_args"], expected_args)
    # sample_input_fn replaced requests with ["ok", ...], so re-scored row
    # requests are [] while output sample input preserves the summary.
    row0, row1 = stage2_captured["rows"]
    self.assertEqual(row0["requests"], [])
    self.assertIsNotNone(row0["metadata"]["telemetry"][0])
    self.assertIsNotNone(row0["metadata"]["telemetry"][1])
    self.assertIsNone(row0["metadata"]["telemetry"][2])
    self.assertNotIn("task_args", row0["metadata"])
    self.assertEqual(row1["metadata"]["utt_id"], "u1")
    self.assertNotIn("task_args", row1["metadata"])
    # Output samples do not fabricate metadata on rows that had none.
    stage2_samples = stage2.per_sample_outputs["roundtrip"]
    self.assertNotIn("metadata", stage2_samples[0])
    self.assertEqual(stage2_samples[0]["input"], ["ok", "fail", "after"])
    self.assertEqual(stage2_samples[0]["task_args"], expected_args)
    self.assertEqual(stage2_samples[1]["metadata"], {"utt_id": "u1"})

  def test_from_samples_omits_metadata_when_not_present_or_overridden(self):
    path = self.create_tempfile(
        content=json.dumps({
            "task": "plain",
            "sample_index": 7,
            "input": [{"op": "x"}],
            "prediction": [{"v": 1}],
            "errors": [None],
            "ground_truth": "gt",
        })
        + "\n"
    ).full_path
    captured_rows: list[Any] = []
    captured_args: dict[str, Any] = {}

    def metric_fn(p, g, r, a):
      del p, g
      captured_rows.extend(r)
      captured_args.update(a)
      return {"ok": 1.0}

    task = tasks.CustomTask(
        name="plain",
        endpoint="op",
        dataset=lambda _: iter([]),
        metric_fn=metric_fn,
    )
    registry = mock.MagicMock()
    registry.get_task.return_value = task
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ), self.assertNoLogs(level="INFO"):
      # Overrides reach metric_fn but never fabricate row/output metadata, and
      # tasks without sample_input_fn get no "requests unavailable" log.
      res = custom.CustomFramework().evaluate(
          None, ["plain"], eval_args={"score_from_samples": path, "k": 1}
      )
    self.assertLen(captured_rows, 1)
    self.assertNotIn("metadata", captured_rows[0])
    self.assertEqual(captured_rows[0]["requests"], [{"op": "x"}])
    self.assertEqual(captured_args, {"k": 1})
    out = res.per_sample_outputs["plain"][0]
    self.assertNotIn("metadata", out)
    self.assertEqual(out["task_args"], {"k": 1})
    self.assertEqual(out["sample_index"], 7)

  def test_from_samples_tolerates_missing_input_and_non_dict_task_args(self):
    path = self.create_tempfile(
        content=json.dumps({
            "task": "sparse",
            "prediction": [{"v": 1}],
            "errors": [None],
            "ground_truth": "gt",
            "task_args": "not-a-dict",
        })
        + "\n"
    ).full_path
    captured: dict[str, Any] = {}

    def metric_fn(p, g, r, a):
      del p, g
      captured["rows"] = list(r)
      captured["task_args"] = a
      return {"ok": 1.0}

    task = tasks.CustomTask(
        name="sparse",
        endpoint="op",
        dataset=lambda _: iter([]),
        metric_fn=metric_fn,
    )
    registry = mock.MagicMock()
    registry.get_task.return_value = task
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ):
      res = custom.CustomFramework().evaluate(
          None, ["sparse"], eval_args={"score_from_samples": path}
      )
    self.assertEqual(captured["rows"][0]["requests"], [])
    self.assertEqual(captured["task_args"], {})
    out = res.per_sample_outputs["sparse"][0]
    self.assertEqual(out["input"], [])
    self.assertNotIn("task_args", out)

  def test_from_samples_multi_task_file_keeps_per_task_args(self):
    records = [
        {
            "task": "a",
            "input": [],
            "prediction": [1],
            "errors": [None],
            "ground_truth": 1,
            "task_args": {"split": "a-split"},
        },
        {
            "task": "b",
            "input": [],
            "prediction": [2],
            "errors": [None],
            "ground_truth": 2,
            "task_args": {"split": "b-split"},
        },
    ]
    path = self.create_tempfile(
        content="".join(json.dumps(r) + "\n" for r in records)
    ).full_path
    seen: dict[str, Any] = {}

    def make_task(name):
      def metric_fn(p, g, r, a):
        del p, g, r
        seen[name] = a
        return {"ok": 1.0}

      return tasks.CustomTask(
          name=name,
          endpoint="op",
          dataset=lambda _: iter([]),
          metric_fn=metric_fn,
      )

    tasks_by_name = {n: make_task(n) for n in ("a", "b")}
    registry = mock.MagicMock()
    registry.get_task.side_effect = tasks_by_name.__getitem__
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ):
      custom.CustomFramework().evaluate(
          None, ["a", "b"], eval_args={"score_from_samples": path, "k": 1}
      )
    self.assertEqual(seen["a"], {"split": "a-split", "k": 1})
    self.assertEqual(seen["b"], {"split": "b-split", "k": 1})

  def test_from_samples_single_task_fallback_only_for_single_requested_task(
      self,
  ):
    path = self.create_tempfile(
        content=json.dumps({
            "task": "t1",
            "sample_index": 0,
            "input": [{"op": "x"}],
            "prediction": [{"v": 1}],
            "errors": [None],
            "ground_truth": "gt",
        })
        + "\n"
    ).full_path
    tasks_by_name = {
        name: tasks.CustomTask(
            name=name,
            endpoint="op",
            dataset=lambda _: iter([]),
            metric_fn=lambda p, g, r, a: {"count": float(len(list(p)))},
        )
        for name in ("alias", "t1", "t2")
    }
    registry = mock.MagicMock()
    registry.get_task.side_effect = tasks_by_name.__getitem__
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ):
      # Single requested task can score a single-task samples file under a
      # different task name.
      res = custom.CustomFramework().evaluate(
          None, ["alias"], eval_args={"score_from_samples": path}
      )
      self.assertEqual(res.aggregated_metrics, {"alias": {"count": 1.0}})

      # Multi-task request must not silently reuse t1's samples for t2.
      with self.assertRaisesRegex(ValueError, "No samples for task 't2'"):
        custom.CustomFramework().evaluate(
            None, ["t1", "t2"], eval_args={"score_from_samples": path}
        )

  def test_from_samples_errors(self):
    framework = custom.CustomFramework()
    with self.assertRaisesRegex(ValueError, "Cannot set both"):
      framework.evaluate(
          None,
          ["t"],
          eval_args={"score_from_samples": "x", "inference_only": "true"},
      )
    with self.assertRaisesRegex(ValueError, "A runner is required"):
      framework.evaluate(None, ["t"])
    with self.assertRaises(FileNotFoundError):
      framework.evaluate(
          None, ["t"], eval_args={"score_from_samples": "/nonexistent.jsonl"}
      )
    path = self.create_tempfile(
        content=json.dumps({"task": "other", "prediction": []})
        + "\n"
        + json.dumps({"task": "another", "prediction": []})
        + "\n"
    ).full_path
    task = tasks.CustomTask(
        name="t",
        endpoint="op",
        dataset=lambda _: iter([]),
        metric_fn=lambda p, g, r, a: {},
    )
    registry = mock.MagicMock()
    registry.get_task.return_value = task
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ):
      with self.assertRaisesRegex(ValueError, "No samples for task 't'"):
        framework.evaluate(
            None, ["t"], eval_args={"score_from_samples": path}
        )

  def test_run_task_rejects_task_args_with_file_dataset(self):
    path = self.create_tempfile(
        "data.jsonl", content='{"requests": [], "ground_truth": 1}\n'
    ).full_path
    task = tasks.CustomTask(
        name="file_with_args",
        endpoint="op",
        dataset=path,
        metric_fn=lambda p, g, r, a: {},
    )
    with self.assertRaisesRegex(ValueError, "file datasets do not accept"):
      custom.CustomFramework()._run_task(
          _runner(), task, mock.MagicMock(), task_args={"x": 1}
      )

  def test_run_task_file_dataset_ignores_server_args(self):
    path = self.create_tempfile(
        "data.jsonl",
        content='{"requests": [], "ground_truth": 1, "metadata": null}\n',
    ).full_path
    captured = {}

    def metric_fn(p, g, r, a):
      del g, r
      captured["task_args"] = a
      return {"n": float(len(list(p)))}

    task = tasks.CustomTask(
        name="file_no_args",
        endpoint="op",
        dataset=path,
        metric_fn=metric_fn,
    )
    metrics, _ = custom.CustomFramework()._run_task(
        _runner(server_args={"model_name": "gemma"}),
        task,
        mock.MagicMock(),
    )
    self.assertEqual(metrics, {"n": 1.0})
    self.assertEqual(captured["task_args"], {"model_name": "gemma"})

  def test_apply_limit(self):
    rows = [{"id": i} for i in range(10)]
    self.assertEqual(list(custom._apply_limit(rows, 3)), rows[:3])
    self.assertEqual(
        list(custom._apply_limit(rows, 0.25)), rows[:3]
    )  # ceil(2.5)
    self.assertEqual(list(custom._apply_limit(rows, 2.0)), rows[:2])

  def test_apply_limit_stops_consuming_rows(self):
    consumed = []

    def gen():
      for i in range(10):
        consumed.append(i)
        yield {"id": i}

    self.assertEqual(
        list(custom._apply_limit(gen(), 2)), [{"id": 0}, {"id": 1}]
    )
    self.assertEqual(consumed, [0, 1])

  def test_apply_samples_other_task_and_string_expr(self):
    rows = [{"id": i} for i in range(5)]
    self.assertEqual(
        list(custom._apply_samples(rows, {"bar": "0"}, "foo")), rows
    )
    self.assertEqual(
        list(custom._apply_samples(rows, "0,2", "foo")),
        [{"id": 0}, {"id": 2}],
    )

  def test_apply_samples_edge_cases(self):
    rows = [{"id": i} for i in range(5)]
    for samples_val, expected_ids in (
        ("::2", [0, 2, 4]),  # Slice expression.
        ([4, 0, 4], [4, 0, 4]),  # Requested order and repeats are kept.
        ([-1, 0], [4, 0]),  # Negative indices count from the end.
        ([1, 9], [1]),  # Out-of-range indices are dropped.
        ([4, 9, 0], [4, 0]),
        ([-10, -1], [4]),  # Out-of-range negative indices are dropped too.
        ([], []),
    ):
      with self.subTest(samples_val=str(samples_val)):
        self.assertEqual(
            [r["id"] for r in custom._apply_samples(rows, samples_val, "foo")],
            expected_ids,
        )

  def test_select_rows_empty_samples_and_zero_limit_select_nothing(self):
    rows = [{"id": i} for i in range(5)]
    self.assertEqual(list(custom._select_rows(rows, "foo", None, None, [])), [])  # pyrefly: ignore[bad-argument-type]
    self.assertEqual(list(custom._select_rows(rows, "foo", 0, None, None)), [])  # pyrefly: ignore[bad-argument-type]

  def test_apply_samples_stops_after_largest_index(self):
    consumed = []

    def gen():
      for i in range(10):
        consumed.append(i)
        yield {"id": i}

    self.assertEqual(
        [r["id"] for r in custom._apply_samples(gen(), "1-2", "foo")], [1, 2]
    )
    self.assertEqual(consumed, [0, 1, 2])

  def test_apply_samples_rejects_invalid_type(self):
    with self.assertRaisesRegex(ValueError, "expected dict, str, or list"):
      custom._apply_samples([], 3, "foo")

  def test_evaluate_raises_on_both_limit_and_samples(self):
    task = tasks.CustomTask(
        name="foo",
        endpoint="op",
        dataset=lambda _: iter([]),
        metric_fn=lambda p, g, r, a: {},
    )
    registry = mock.MagicMock()
    registry.get_task.return_value = task
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ):
      with self.assertRaisesRegex(ValueError, "'limit' or 'samples'"):
        custom.CustomFramework().evaluate(
            _runner(),
            ["foo"],
            limit=2,
            eval_args={"samples": "0"},
        )

  def test_run_task_raises_on_conflicting_slicing(self):
    framework = custom.CustomFramework()
    task = tasks.CustomTask(
        name="t",
        endpoint="op",
        dataset=lambda _: iter([]),
        metric_fn=lambda p, g, r, a: {},
    )
    for kwargs, pattern in (
        ({"limit": 1, "sample_range": (0, 1)}, "'limit' or 'sample_range'"),
        ({"limit": 1, "samples": "0"}, "'limit' or 'samples'"),
    ):
      with self.subTest(**{k: str(v) for k, v in kwargs.items()}):
        with self.assertRaisesRegex(ValueError, pattern):
          framework._run_task(_runner(), task, mock.MagicMock(), **kwargs)

  def test_run_task_applies_limit_and_sample_range(self):
    rows = [{"requests": [], "ground_truth": i} for i in range(5)]
    task = tasks.CustomTask(
        name="sliced",
        endpoint="op",
        dataset=lambda _: iter(rows),
        metric_fn=lambda p, g, r, a: {
            "gts": list(g),
            "row_gts": [row["ground_truth"] for row in r],
        },
    )
    framework = custom.CustomFramework()
    limited, _ = framework._run_task(_runner(), task, mock.MagicMock(), limit=2)
    ranged, _ = framework._run_task(
        _runner(), task, mock.MagicMock(), sample_range=(1, 3)
    )
    self.assertEqual(limited, {"gts": [0, 1], "row_gts": [0, 1]})
    self.assertEqual(ranged, {"gts": [1, 2, 3], "row_gts": [1, 2, 3]})

  def test_run_task_streams_dataset_and_closes_it(self):
    events = []

    def dataset(_):
      for i in range(5):
        events.append(f"setup_{i}")
        try:
          yield {"requests": [{"id": i}], "ground_truth": i}
        finally:
          events.append(f"cleanup_{i}")

    def handler(request):
      req_id = json.loads(request.content)["id"]
      events.append(f"post_{req_id}")
      return httpx.Response(200, json=req_id)

    task = tasks.CustomTask(
        name="streamed",
        endpoint="op",
        dataset=dataset,
        metric_fn=lambda p, g, r, a: {"preds": [r[0] for r in p]},
    )
    framework = custom.CustomFramework()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
      result, _ = framework._run_task(_runner(), task, client, limit=2)
    self.assertEqual(result, {"preds": [0, 1]})
    # Rows are produced one at a time, and the row after the limit is never
    # produced; closing the dataset runs the cleanup of the last row.
    self.assertEqual(
        events,
        [
            "setup_0", "post_0", "cleanup_0",
            "setup_1", "post_1", "cleanup_1",
        ],
    )  # fmt: skip

  def test_supported_task_ids(self):
    registry = mock.MagicMock()
    registry.get_all_tasks.return_value = ["a", "b"]
    with mock.patch.object(
        custom.tasks_registry.TaskRegistry,
        "global_registry",
        return_value=registry,
    ):
      self.assertEqual(custom.CustomFramework.supported_task_ids(), ["a", "b"])

  def test_turn_driver_chains_responses_and_records_outcome(self):
    rows = [{
        "requests": [
            {"model": "gemma", "input": "one", "temperature": 0.0},
            {"model": "gemma", "input": "two", "temperature": 0.0},
            {"model": "gemma", "input": "three", "temperature": 0.0},
        ],
        "ground_truth": "gt",
    }]
    seen = []

    def handler(request):
      body = json.loads(request.content)
      seen.append(body)
      return httpx.Response(
          200, json={"id": f"resp_{len(seen)}", "output_text": body["input"]}
      )

    captured: dict[str, Any] = {}

    def metric_fn(preds, gts, rs, task_args):
      del gts, task_args
      captured["preds"] = list(preds)
      captured["rows"] = list(rs)
      return {}

    task = tasks.CustomTask(
        name="chained",
        endpoint="v1/responses",
        dataset=lambda _: iter(rows),
        metric_fn=metric_fn,
        turn_driver=tasks.chain_previous_response_id,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
      _, samples = custom.CustomFramework()._run_task(_runner(), task, client)

    self.assertEqual(
        seen,
        [
            {"model": "gemma", "input": "one", "temperature": 0.0},
            {"input": "two", "previous_response_id": "resp_1"},
            {"input": "three", "previous_response_id": "resp_2"},
        ],
    )
    row = captured["rows"][0]
    self.assertEqual(row["requests"], seen)
    self.assertEqual(row["metadata"]["errors"], [None, None, None])
    self.assertLen(row["metadata"]["telemetry"], 3)
    self.assertEqual(row["metadata"]["stop_reason"], tasks.STOP_COMPLETED)
    self.assertNotIn("driver_error", row["metadata"])
    self.assertEqual(
        [p["output_text"] for p in captured["preds"][0]],
        ["one", "two", "three"],
    )
    self.assertEqual(samples[0]["input"], seen)
    self.assertEqual(samples[0]["stop_reason"], tasks.STOP_COMPLETED)
    self.assertNotIn("driver_error", samples[0])
    self.assertNotIn("metadata", samples[0])

  def test_turn_driver_stops_conversation_at_first_failed_request(self):
    rows = [{
        "requests": [{"input": "a"}, {"input": "b"}, {"input": "c"}],
        "ground_truth": None,
    }]
    seen = []

    def handler(request):
      seen.append(json.loads(request.content))
      if len(seen) == 2:
        return httpx.Response(409, text="invalidated")
      return httpx.Response(200, json={"id": f"resp_{len(seen)}"})

    task = tasks.CustomTask(
        name="conflict",
        endpoint="v1/responses",
        dataset=lambda _: iter(rows),
        metric_fn=lambda p, g, r, a: {},
        turn_driver=tasks.chain_previous_response_id,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
      _, samples = custom.CustomFramework()._run_task(_runner(), task, client)

    self.assertLen(seen, 2)
    self.assertLen(samples[0]["input"], 2)
    self.assertEqual(samples[0]["prediction"], [{"id": "resp_1"}, None])
    self.assertIsNone(samples[0]["errors"][0])
    self.assertEqual(samples[0]["errors"][1], "HTTP 409: invalidated")
    self.assertLen(samples[0]["telemetry"], 2)
    self.assertEqual(samples[0]["stop_reason"], tasks.STOP_HTTP_ERROR)

  def test_turn_driver_failures_are_recorded_per_row(self):
    def raising_driver(turn_index, sent, prev, row, task_args):
      del sent, prev, task_args
      if turn_index == 1 and row["ground_truth"] == "raise":
        raise RuntimeError("simulator unavailable")
      if turn_index == 1:
        return tasks.TurnDecision(error="bad turn")
      return {"input": row["ground_truth"]}

    rows = [
        {"requests": [], "ground_truth": "raise"},
        {"requests": [], "ground_truth": "decision"},
    ]
    captured: dict[str, Any] = {}

    def metric_fn(p, g, rs, a):
      del p, g, a
      captured["rows"] = list(rs)
      return {}

    task = tasks.CustomTask(
        name="driver_errors",
        endpoint="v1/responses",
        dataset=lambda _: iter(rows),
        metric_fn=metric_fn,
        turn_driver=raising_driver,
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"id": "resp"})
        )
    ) as client, self.assertLogs(level="ERROR") as logs:
      _, samples = custom.CustomFramework()._run_task(_runner(), task, client)

    # Driver exceptions are logged with their traceback; driver-reported
    # errors are not.
    self.assertLen(logs.records, 1)
    self.assertIn("Turn driver failed at turn 1", logs.output[0])
    self.assertIn("simulator unavailable", logs.output[0])

    for sample, expected_error in zip(
        samples,
        ("RuntimeError: simulator unavailable", "bad turn"),
        strict=True,
    ):
      # Only the attempted request is recorded, so per-request lists stay
      # aligned and `input` stays a list of request dicts.
      self.assertEqual(sample["input"], [{"input": sample["ground_truth"]}])
      self.assertEqual(sample["errors"], [None])
      self.assertLen(sample["telemetry"], 1)
      self.assertEqual(sample["stop_reason"], tasks.STOP_DRIVER_ERROR)
      self.assertEqual(sample["driver_error"], expected_error)
    self.assertEqual(
        captured["rows"][0]["metadata"]["driver_error"],
        "RuntimeError: simulator unavailable",
    )

  def test_turn_driver_decision_precedence_and_result_type(self):
    decisions = {
        # A request wins over a stop reason, which is ignored.
        0: tasks.TurnDecision(request={"turn": 0}, stop_reason="ignored"),
        # An error wins over a request, which is not sent.
        1: tasks.TurnDecision(request={"turn": 1}, error="aborted"),
    }

    def decision_driver(turn_index, sent, prev, row, task_args):
      del sent, prev, row, task_args
      return decisions[turn_index]

    def string_driver(turn_index, sent, prev, row, task_args):
      del turn_index, sent, prev, row, task_args
      return "not a request"

    for driver, expected_inputs, expected_error in (
        (decision_driver, [{"turn": 0}], "aborted"),
        (
            string_driver,
            [],
            (
                "Turn driver returned str; expected a dict, a TurnDecision, or"
                " None."
            ),
        ),
    ):
      with self.subTest(driver=driver.__name__):
        task = tasks.CustomTask(
            name="precedence",
            endpoint="op",
            dataset=lambda _: iter([{"requests": [], "ground_truth": None}]),
            metric_fn=lambda p, g, r, a: {},
            turn_driver=driver,
        )
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={})
            )
        ) as client:
          _, samples = custom.CustomFramework()._run_task(
              _runner(), task, client
          )
        self.assertEqual(samples[0]["input"], expected_inputs)
        self.assertEqual(samples[0]["stop_reason"], tasks.STOP_DRIVER_ERROR)
        self.assertEqual(samples[0]["driver_error"], expected_error)

  def test_turn_driver_max_turns_task_arg_works_with_file_dataset(self):
    path = self.create_tempfile(
        "chains.jsonl",
        content=json.dumps({
            "requests": [{"input": "a"}, {"input": "b"}, {"input": "c"}],
            "ground_truth": None,
        })
        + "\n",
    ).full_path
    captured: dict[str, Any] = {}

    def metric_fn(p, g, r, task_args):
      del p, g, r
      captured["task_args"] = task_args
      return {}

    task = tasks.CustomTask(
        name="file_chain",
        endpoint="v1/responses",
        dataset=path,
        metric_fn=metric_fn,
        turn_driver=tasks.chain_previous_response_id,
    )
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda request: httpx.Response(200, json={"id": "resp"})
        )
    ) as client:
      _, samples = custom.CustomFramework()._run_task(
          _runner(), task, client, task_args={"max_turns": "2"}
      )
    self.assertLen(samples[0]["input"], 2)
    self.assertEqual(samples[0]["stop_reason"], tasks.STOP_MAX_TURNS)
    # The cap is still visible to metric_fn.
    self.assertEqual(captured["task_args"], {"max_turns": "2"})

  def test_turn_driver_respects_max_turns(self):
    def endless_driver(turn_index, sent, prev, row, task_args):
      del sent, prev, row, task_args
      return {"turn": turn_index}

    def three_turn_driver(turn_index, sent, prev, row, task_args):
      del sent, prev, row, task_args
      return {"turn": turn_index} if turn_index < 3 else None

    rows = [{"requests": [], "ground_truth": None}]
    for driver, task_max_turns, task_args, expected_turns, expected_reason in (
        (endless_driver, None, {"max_turns": "2"}, 2, tasks.STOP_MAX_TURNS),
        (endless_driver, 4, None, 4, tasks.STOP_MAX_TURNS),
        # A null task arg falls back to the task's own cap.
        (endless_driver, 4, {"max_turns": None}, 4, tasks.STOP_MAX_TURNS),
        (endless_driver, None, {"max_turns": 3}, 3, tasks.STOP_MAX_TURNS),
        # A driver that ends exactly at the cap completed the conversation.
        (three_turn_driver, 3, None, 3, tasks.STOP_COMPLETED),
    ):
      with self.subTest(
          driver=driver.__name__, max_turns=task_max_turns, args=task_args
      ):
        task = tasks.CustomTask(
            name="capped",
            endpoint="op",
            dataset=lambda _: iter(rows),
            metric_fn=lambda p, g, r, a: {},
            turn_driver=driver,
            max_turns=task_max_turns,
        )
        with httpx.Client(
            transport=httpx.MockTransport(
                lambda request: httpx.Response(200, json={})
            )
        ) as client:
          _, samples = custom.CustomFramework()._run_task(
              _runner(), task, client, task_args=task_args
          )
        self.assertLen(samples[0]["input"], expected_turns)
        self.assertEqual(samples[0]["stop_reason"], expected_reason)

  def test_turn_driver_rejects_invalid_max_turns_task_arg(self):
    task = tasks.CustomTask(
        name="bad_cap",
        endpoint="op",
        dataset=lambda _: iter([]),
        metric_fn=lambda p, g, r, a: {},
        turn_driver=tasks.chain_previous_response_id,
    )
    for bad in ("zero", "2.5", 0, -2, True, 2.5, [3]):
      with self.subTest(max_turns=bad):
        with self.assertRaisesRegex(ValueError, "'max_turns' must be"):
          custom.CustomFramework()._run_task(
              _runner(), task, mock.MagicMock(), task_args={"max_turns": bad}
          )

  def test_turn_driver_lifecycle_runs_setup_once_and_always_tears_down(self):

    class _RecordingDriver(tasks.TurnDriver):

      def __init__(self, fail_setup: bool = False):
        self.events: list[Any] = []
        self._fail_setup = fail_setup

      def setup(self, task_args):
        self.events.append(("setup", dict(task_args)))
        if self._fail_setup:
          raise ValueError("missing API key")

      def next_request(self, turn_index, sent, prev, row, task_args):
        del sent, prev, task_args
        self.events.append(("turn", row["ground_truth"], turn_index))
        return {"turn": turn_index} if turn_index == 0 else None

      def teardown(self):
        self.events.append("teardown")

    rows = [
        {"requests": [], "ground_truth": 0},
        {"requests": [], "ground_truth": 1},
    ]
    handler = mock.MagicMock(return_value=httpx.Response(200, json={}))

    driver = _RecordingDriver()
    task = tasks.CustomTask(
        name="lifecycle",
        endpoint="op",
        dataset=lambda _: iter(rows),
        metric_fn=lambda p, g, r, a: {},
        turn_driver=driver,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
      custom.CustomFramework()._run_task(
          _runner(server_args={"model_name": "gemma"}),
          task,
          client,
          task_args={"user_sim_model": "sim"},
      )
    self.assertEqual(
        driver.events,
        [
            ("setup", {"model_name": "gemma", "user_sim_model": "sim"}),
            ("turn", 0, 0),
            ("turn", 0, 1),
            ("turn", 1, 0),
            ("turn", 1, 1),
            "teardown",
        ],
    )

    # Teardown also runs when evaluation fails mid-run.
    driver = _RecordingDriver()
    task.turn_driver = driver
    task.sample_input_fn = mock.MagicMock(side_effect=RuntimeError("bad row"))
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
      with self.assertRaisesRegex(RuntimeError, "bad row"):
        custom.CustomFramework()._run_task(_runner(), task, client)
    self.assertEqual(driver.events[-1], "teardown")

    # A failing setup fails the run before any request is sent.
    handler.reset_mock()
    driver = _RecordingDriver(fail_setup=True)
    task.turn_driver = driver
    task.sample_input_fn = None
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
      with self.assertRaisesRegex(ValueError, "missing API key"):
        custom.CustomFramework()._run_task(_runner(), task, client)
    handler.assert_not_called()
    self.assertNotIn("teardown", driver.events)

  def test_turn_driver_time_is_excluded_from_request_latency(self):
    clock = [0.0]

    def driver(turn_index, sent, prev, row, task_args):
      del sent, prev, row, task_args
      clock[0] += 100.0  # A slow simulated user.
      return {"turn": turn_index} if turn_index < 2 else None

    def handler(request):
      del request
      clock[0] += 1.0
      return httpx.Response(200, json={})

    task = tasks.CustomTask(
        name="timed",
        endpoint="op",
        dataset=lambda _: iter([{"requests": [], "ground_truth": None}]),
        metric_fn=lambda p, g, r, a: {},
        turn_driver=driver,
    )
    with mock.patch.object(
        custom, "time", autospec=True
    ) as fake_time, httpx.Client(
        transport=httpx.MockTransport(handler)
    ) as client:
      # Only custom.py sees the fake clock; httpx keeps the real one.
      fake_time.perf_counter.side_effect = lambda: clock[0]
      _, samples = custom.CustomFramework()._run_task(_runner(), task, client)
    self.assertEqual(
        samples[0]["telemetry"], [{"latency_sec": 1.0}, {"latency_sec": 1.0}]
    )

  def test_turn_driver_staged_round_trip_preserves_outcomes(self):
    rows = [{
        "requests": [{"input": "a"}, {"input": "b"}],
        "ground_truth": "gt",
        "metadata": {"conversation_id": "c0"},
    }]
    seen = []

    def handler(request):
      seen.append(json.loads(request.content))
      status = "incomplete" if len(seen) == 1 else "completed"
      return httpx.Response(200, json={"id": "resp_1", "status": status})

    captured: dict[str, Any] = {}

    def metric_fn(p, g, rs, a):
      del p, g, a
      captured["rows"] = list(rs)
      return {"n": 1.0}

    def summarize(row):
      return [request["input"] for request in row["requests"]]

    for sample_input_fn in (None, summarize):
      with self.subTest(sample_input_fn=sample_input_fn is not None):
        seen.clear()
        task = tasks.CustomTask(
            name="staged_turns",
            endpoint="v1/responses",
            dataset=lambda _: iter(rows),
            metric_fn=metric_fn,
            sample_input_fn=sample_input_fn,
            turn_driver=tasks.chain_previous_response_id,
        )
        registry = mock.MagicMock()
        registry.get_task.return_value = task
        with mock.patch.object(
            custom.tasks_registry.TaskRegistry,
            "global_registry",
            return_value=registry,
        ), mock.patch.object(
            custom.httpx,
            "Client",
            return_value=httpx.Client(transport=httpx.MockTransport(handler)),
        ):
          stage1 = custom.CustomFramework().evaluate(
              _runner(), ["staged_turns"], eval_args={"inference_only": True}
          )
        # The truncated first turn ends the chain before a doomed second turn.
        self.assertLen(seen, 1)
        stage1_sample = stage1.per_sample_outputs["staged_turns"][0]
        self.assertEqual(
            stage1_sample["stop_reason"],
            tasks.STOP_INCOMPLETE_PREVIOUS_RESPONSE,
        )
        self.assertEqual(stage1_sample["metadata"], {"conversation_id": "c0"})

        samples_path = self.create_tempfile().full_path
        with open(samples_path, "w", encoding="utf-8") as f:
          f.write(
              json.dumps(
                  {"task": "staged_turns", "sample_index": 0, **stage1_sample}
              )
              + "\n"
          )
        with mock.patch.object(
            custom.tasks_registry.TaskRegistry,
            "global_registry",
            return_value=registry,
        ):
          stage2 = custom.CustomFramework().evaluate(
              None,
              ["staged_turns"],
              eval_args={"score_from_samples": samples_path},
          )
        self.assertEqual(stage2.aggregated_metrics["staged_turns"], {"n": 1.0})
        row = captured["rows"][0]
        metadata = row["metadata"]
        self.assertEqual(metadata["conversation_id"], "c0")
        self.assertEqual(metadata["errors"], [None])
        self.assertEqual(
            metadata["stop_reason"], tasks.STOP_INCOMPLETE_PREVIOUS_RESPONSE
        )
        stage2_sample = stage2.per_sample_outputs["staged_turns"][0]
        self.assertEqual(
            stage2_sample["stop_reason"],
            tasks.STOP_INCOMPLETE_PREVIOUS_RESPONSE,
        )
        self.assertEqual(stage2_sample["metadata"], {"conversation_id": "c0"})
        if sample_input_fn is None:
          self.assertEqual(row["requests"], [{"input": "a"}])
          self.assertNotIn("sample_input", metadata)
        else:
          self.assertEqual(row["requests"], [])
          self.assertEqual(metadata["sample_input"], ["a"])


def _runner(
    request_timeout_sec: float | None = None,
    server_args: dict[str, Any] | None = None,
) -> http_server.HttpServerRunner:
  return http_server.HttpServerRunner(
      http_server.HttpServerRunner.Config(
          runner_type=runners_base.RunnerType.HTTP_SERVER,
          server_url="http://dummy",
          request_timeout_sec=request_timeout_sec,
          server_args=server_args or {},
      )
  )


if __name__ == "__main__":
  absltest.main()
