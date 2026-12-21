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

"""Tests for the XR language teacher task: dataset building and metrics."""

import base64
import json
import pathlib
import struct
from typing import Any

from absl.testing import absltest

from examples.model_eval import xr_language_teacher_custom_task as task
from PIL import Image


def _response(
    *,
    reply: str,
    card: dict[str, str] | None,
    tagged: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
  """Builds a chat-completion response wrapping a TurnResponse payload."""
  tagged = tagged if tagged is not None else reply
  raw = f"<reply>{tagged}</reply>"
  payload = {
      "raw_response": raw,
      "clean_reply": reply.replace("<target>", "").replace("</target>", ""),
      "reply_with_target_tags": tagged,
      "card": card,
      "card_added": card is not None,
      "elapsed_ms": 1000,
      "completion_tokens": 50,
  }
  payload.update(extra or {})
  return {"choices": [{"message": {"content": json.dumps(payload)}}]}


def _gt(
    kind: str | None,
    expect_card: bool,
    learn: str = "es-ES",
    **overrides: Any,
) -> dict[str, Any]:
  gt = {
      "label": "suitcase",
      "main_language": "en-US",
      "learn_language": learn,
      "turn1_kind": kind,
      "turn1_expect_card": expect_card,
      "image_index": 2,
      "follow_ups": [],
  }
  gt.update(overrides)
  return gt


_CARD = {
    "word": "la maleta",
    "meaning": "the suitcase",
    "example": "¿Cuánto cuesta la maleta?",
    "example_translation": "How much is the suitcase?",
}
_CARD_REPLY = (
    "That's <target>la maleta</target>! Ask:"
    " <target>¿Cuánto cuesta la maleta?</target>"
)


def _write_wav(path: pathlib.Path, num_samples: int = 160) -> bytes:
  """Writes a tiny 16 kHz mono 16-bit PCM WAV and returns its bytes."""
  pcm = struct.pack(f"<{num_samples}h", *([7] * num_samples))
  header = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVE"
  header += b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 16000, 32000, 2, 16)
  header += b"data" + struct.pack("<I", len(pcm))
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(header + pcm)
  return header + pcm


class DatasetTest(absltest.TestCase):
  """Request construction for Core Chat (multi-turn) vs. E2E (single-turn)."""

  def setUp(self):
    super().setUp()
    self.root = pathlib.Path(self.create_tempdir().full_path)
    Image.new("RGB", (64, 48), (200, 10, 10)).save(self.root / "cup.jpg")
    self.manifest = self.root / "manifest.jsonl"
    rows = [
        {
            "image": "cup.jpg",
            "label": "cup",
            "question": "What is this?",
            "turn1_kind": "identify",
            "follow_ups": [
                {"question": "How do I pronounce it?", "expect_card": False},
                {
                    "question": "What about the spoon?",
                    "expect_card": True,
                    "expect_word_label": "spoon",
                },
            ],
        },
        {"image": "cup.jpg", "label": "cup"},
    ]
    with self.manifest.open("w", encoding="utf-8") as f:
      for row in rows:
        f.write(json.dumps(row) + "\n")

  def _rows(self, **args):
    return list(
        task.xr_language_teacher_dataset({
            "manifest": str(self.manifest),
            "main_language": "en-US",
            "learn_language": "es-ES",
            **args,
        })
    )

  def test_core_chat_mode_emits_follow_ups(self):
    rows = self._rows()
    self.assertLen(rows, 2)
    turn1 = rows[0]["requests"][0]
    self.assertEqual(turn1["question"], "What is this?")
    self.assertFalse(turn1["enable_tts"])
    self.assertNotIn("tts_engine", turn1)
    self.assertNotIn("question_audio_base64", turn1)
    self.assertLen(rows[0]["requests"], 3)
    self.assertEqual(
        rows[0]["requests"][1]["question"], "How do I pronounce it?"
    )
    gt = rows[0]["ground_truth"]
    self.assertFalse(gt["e2e_mode"])
    self.assertFalse(gt["enable_asr"])
    self.assertLen(gt["follow_ups"], 2)
    self.assertEqual(gt["follow_ups"][1]["expect_word_label"], "spoon")
    # Row without a question sends none.
    self.assertNotIn("question", rows[1]["requests"][0])

  def test_invalid_speech_engine_rejected(self):
    with self.assertRaisesRegex(ValueError, "asr_engine"):
      self._rows(asr_engine="whisper")
    self.assertIn("SPEECH_PROCESSOR", task.ASR_ENGINES)
    self.assertIn("POCKET_TTS", task.TTS_ENGINES)
    self.assertIn("MEDIAPIPE_POCKET_TTS_100M", task.TTS_ENGINES)
    with self.assertRaisesRegex(ValueError, "tts_engine"):
      self._rows(tts_engine="gemini")

  def test_max_follow_ups_caps_follow_up_turns(self):
    rows_zero = self._rows(max_follow_ups="0")
    self.assertLen(rows_zero[0]["requests"], 1)
    self.assertEqual(rows_zero[0]["ground_truth"]["follow_ups"], [])
    rows_one = self._rows(max_follow_ups="1")
    self.assertLen(rows_one[0]["requests"], 2)
    self.assertLen(rows_one[0]["ground_truth"]["follow_ups"], 1)
    # E2E mode also respects explicit max_follow_ups.
    rows_e2e_one = self._rows(enable_tts="true", max_follow_ups="1")
    self.assertLen(rows_e2e_one[0]["requests"], 2)
    self.assertTrue(rows_e2e_one[0]["requests"][1]["enable_tts"])
    with self.assertRaisesRegex(ValueError, "max_follow_ups"):
      self._rows(max_follow_ups="-2")

  def test_e2e_mode_is_single_turn_with_audio_lookup(self):
    audio_dir = self.root / "audio"
    rel = task.question_audio_relpath("en-US", "What is this?")
    self.assertTrue(rel.startswith("en-us/"))
    self.assertTrue(rel.endswith(".wav"))
    wav = _write_wav(audio_dir / rel)

    rows = self._rows(
        enable_asr="true",
        audio_dir=str(audio_dir),
        enable_tts="1",
        tts_engine="android-native",
        asr_engine="MLKIT_BASIC",
    )
    self.assertLen(rows, 2)
    # Follow-ups are dropped in E2E mode even though the manifest has them.
    self.assertLen(rows[0]["requests"], 1)
    turn1 = rows[0]["requests"][0]
    self.assertNotIn("question", turn1)
    self.assertEqual(base64.b64decode(turn1["question_audio_base64"]), wav)
    self.assertEqual(turn1["asr_engine"], "MLKIT_BASIC")
    self.assertTrue(turn1["enable_tts"])
    self.assertEqual(turn1["tts_engine"], "ANDROID_NATIVE")
    self.assertTrue(turn1["capture_tts_audio"])
    gt = rows[0]["ground_truth"]
    self.assertTrue(gt["e2e_mode"])
    self.assertTrue(gt["enable_asr"])
    self.assertTrue(gt["enable_tts"])
    self.assertEqual(gt["question"], "What is this?")
    self.assertEqual(gt["question_audio"], str(audio_dir / rel))
    self.assertEqual(gt["follow_ups"], [])
    # Row without a question: no audio, still receives explicit asr_engine for
    # language gating, still TTS, still single-turn.
    turn1_b = rows[1]["requests"][0]
    self.assertNotIn("question_audio_base64", turn1_b)
    self.assertEqual(turn1_b["asr_engine"], "MLKIT_BASIC")
    self.assertTrue(turn1_b["enable_tts"])
    self.assertFalse(rows[1]["ground_truth"]["enable_asr"])

  def test_core_chat_forwards_explicit_speech_engines(self):
    rows = self._rows(
        asr_engine="SPEECH_PROCESSOR",
        tts_engine="MEDIAPIPE_KOKORO_82M",
    )
    turn1 = rows[0]["requests"][0]
    self.assertFalse(turn1["enable_tts"])
    self.assertEqual(turn1["asr_engine"], "SPEECH_PROCESSOR")
    self.assertEqual(turn1["tts_engine"], "MEDIAPIPE_KOKORO_82M")
    self.assertNotIn("question_audio_base64", turn1)
    self.assertNotIn("capture_tts_audio", turn1)

  def test_e2e_tts_only_keeps_typed_question_and_capture_flag(self):
    rows = self._rows(enable_tts="true", capture_tts_audio="false")
    turn1 = rows[0]["requests"][0]
    self.assertEqual(turn1["question"], "What is this?")
    self.assertTrue(turn1["enable_tts"])
    self.assertFalse(turn1["capture_tts_audio"])
    self.assertLen(rows[0]["requests"], 1)
    self.assertFalse(rows[0]["ground_truth"]["enable_asr"])

  def test_explicit_question_audio_field_and_missing_audio_errors(self):
    audio_dir = self.root / "audio"
    _write_wav(audio_dir / "custom.wav")
    with self.manifest.open("w", encoding="utf-8") as f:
      f.write(
          json.dumps({
              "image": "cup.jpg",
              "label": "cup",
              "question": "Hi",
              "question_audio": "custom.wav",
          })
          + "\n"
      )
    rows = self._rows(enable_asr="true", audio_dir=str(audio_dir))
    self.assertIn("question_audio_base64", rows[0]["requests"][0])
    self.assertEqual(
        rows[0]["ground_truth"]["question_audio"],
        str(audio_dir / "custom.wav"),
    )
    # Without audio_dir the explicit path resolves against the manifest dir.
    with self.assertRaisesRegex(ValueError, "question_audio not found"):
      self._rows(enable_asr="true")
    # Deterministic lookup with no synthesized file is an error, not a silent
    # fallback to the typed question.
    with self.manifest.open("w", encoding="utf-8") as f:
      f.write(
          json.dumps({"image": "cup.jpg", "label": "cup", "question": "Hi"})
      )
    with self.assertRaisesRegex(ValueError, "No synthesized audio"):
      self._rows(enable_asr="true", audio_dir=str(audio_dir))
    with self.assertRaisesRegex(ValueError, "audio_dir"):
      self._rows(enable_asr="true")


class AsrErrorRateTest(absltest.TestCase):

  def test_wer_and_cer(self):
    self.assertEqual(
        task.asr_error_rates("What is this?", "what is this"), (0, 0)
    )
    wer, cer = task.asr_error_rates("What is this?", "What is that?")
    self.assertAlmostEqual(wer, 1 / 3)
    self.assertGreater(cer, 0.0)
    self.assertLess(cer, 0.5)
    self.assertEqual(task.asr_error_rates("What is this?", ""), (1.0, 1.0))
    self.assertEqual(task.asr_error_rates("", ""), (0.0, 0.0))
    self.assertEqual(task.asr_error_rates("", "noise"), (1.0, 1.0))
    # Accents / punctuation are forgiven.
    self.assertEqual(
        task.asr_error_rates("¿Cuánto cuesta?", "cuanto cuesta", "es-ES"),
        (0.0, 0.0),
    )
    # Unspaced scripts score per character.
    wer_ja, _ = task.asr_error_rates(
        "これはなんですか", "これはなんですが", "ja-JP"
    )
    self.assertAlmostEqual(wer_ja, 1 / 8)
    # Hindi vowel matras must be preserved, not split into spaces.
    self.assertEqual(
        task.asr_error_rates("यह कितने का है?", "यह कितने का है", "hi-IN"),
        (0.0, 0.0),
    )
    wer_hi, cer_hi = task.asr_error_rates("किताब", "कताब", "hi-IN")
    self.assertEqual(wer_hi, 1.0)
    self.assertGreater(cer_hi, 0.0)


class DemonstrativeTest(absltest.TestCase):

  def test_detects_bare_demonstratives(self):
    self.assertTrue(task._has_bare_demonstrative("¿Cuánto cuesta esto?", "es"))
    self.assertFalse(
        task._has_bare_demonstrative("¿Cuánto cuesta la maleta?", "es-ES")
    )
    self.assertTrue(task._has_bare_demonstrative("Combien ça coûte ?", "fr"))
    self.assertTrue(task._has_bare_demonstrative("これはいくらですか", "ja-JP"))
    self.assertFalse(
        task._has_bare_demonstrative("このスーツケースはいくらですか", "ja")
    )
    self.assertFalse(
        task._has_bare_demonstrative("Wie viel kostet das Buch?", "de-DE")
    )
    self.assertTrue(task._has_bare_demonstrative("यह कितने का है?", "hi-IN"))
    self.assertTrue(task._has_bare_demonstrative("इसे क्या कहते हैं?", "hi-IN"))
    self.assertTrue(task._has_bare_demonstrative("इसका नाम क्या है?", "hi-IN"))
    # "it" / "this" inside other words must not match.
    self.assertFalse(
        task._has_bare_demonstrative("How much is the suitcase?", "en-US")
    )
    self.assertFalse(task._has_bare_demonstrative("", "es"))


class Turn1KindMetricsTest(absltest.TestCase):

  def _metrics(self, rows):
    preds = [[r] for r, _ in rows]
    gts = [g for _, g in rows]
    return task.xr_language_teacher_metrics(iter(preds), iter(gts), iter([]))

  def test_identify_row_requires_card(self):
    good = _response(reply=_CARD_REPLY, card=_CARD)
    bad = _response(reply="That is a suitcase.", card=None)
    m = self._metrics(
        [(good, _gt("identify", True)), (bad, _gt("identify", True))]
    )
    self.assertEqual(m["turn1_card_gating_acc"], 0.5)
    self.assertEqual(m["turn1_card_gating_acc_identify"], 0.5)
    self.assertEqual(m["turn1_kind_identify_n"], 2.0)
    self.assertEqual(m["turn1_kind_identify_format_lenient"], 0.5)
    self.assertEqual(m["turn1_img2_format_lenient"], 0.5)
    self.assertNotIn("turn1_asr_n", m)
    self.assertNotIn("turn1_tts_n", m)

  def test_e2e_asr_and_tts_metrics(self):
    tts_ok = {
        "tts_enabled": True,
        "tts_audio_captured": True,
        "tts_filler_spoken": True,
        "tts_filler_presynthesized": True,
        "tts_filler_duration_ms": 420.0,
        "pass2_decision": "EXTRACT",
        "tts_segments": [
            {
                "text": "That's",
                "language_code": "en-US",
                "audio_wav_base64": "AA",
            },
            {
                "text": "la maleta",
                "language_code": "es-ES",
                "audio_wav_base64": "AA",
            },
        ],
        "tts_audio_duration_ms": 1200.0,
        "asr_transcript": "what is this",
    }
    tts_bad = {
        "tts_enabled": True,
        "tts_audio_captured": False,
        "tts_filler_spoken": False,
        "tts_filler_presynthesized": False,
        "pass2_decision": "SKIP",
        "tts_segments": [
            {"text": "<reply>That's la maleta", "language_code": "en-US"},
        ],
        "asr_transcript": "",
    }
    good = _response(reply=_CARD_REPLY, card=_CARD, extra=tts_ok)
    bad = _response(reply=_CARD_REPLY, card=_CARD, extra=tts_bad)
    gt = _gt("identify", True, enable_asr=True, enable_tts=True, e2e_mode=True)
    gt["question"] = "What is this?"
    m = self._metrics([(good, gt), (bad, gt)])
    self.assertEqual(m["turn1_asr_n"], 2.0)
    self.assertEqual(m["turn1_asr_non_empty_rate"], 0.5)
    self.assertEqual(m["turn1_asr_exact_match"], 0.5)
    self.assertAlmostEqual(m["turn1_asr_wer"], 0.5)
    self.assertAlmostEqual(m["turn1_asr_cer"], 0.5)
    self.assertEqual(m["turn1_tts_n"], 2.0)
    self.assertEqual(m["turn1_tts_segments_emitted_rate"], 1.0)
    self.assertEqual(m["turn1_tts_has_target_locale_segment_rate"], 0.5)
    self.assertEqual(m["turn1_tts_segment_text_clean_rate"], 0.5)
    self.assertEqual(m["turn1_tts_audio_captured_rate"], 0.5)
    self.assertEqual(m["turn1_tts_all_segments_have_audio_rate"], 0.5)
    self.assertEqual(m["turn1_tts_filler_spoken_rate"], 0.5)
    self.assertEqual(m["turn1_tts_filler_presynthesized_rate"], 0.5)
    self.assertEqual(m["turn1_tts_filler_duration_ms_mean"], 420.0)
    self.assertEqual(m["turn1_pass2_decision_extract_rate"], 0.5)
    self.assertEqual(m["turn1_pass2_decision_skip_rate"], 0.5)
    self.assertEqual(m["turn1_pass2_decision_reuse_session_card_rate"], 0.0)
    self.assertEqual(m["turn1_tts_audio_duration_ms_mean"], 1200.0)

  def test_failed_e2e_row_counts_as_empty_transcript(self):
    # The device rejects an E2E turn whose ASR transcript is empty (HTTP 422),
    # so the row has no response at all; it must still count against ASR.
    good = _response(
        reply=_CARD_REPLY, card=_CARD, extra={"asr_transcript": "what is this"}
    )
    gt = _gt("identify", True, enable_asr=True, e2e_mode=True)
    gt["question"] = "What is this?"
    m = self._metrics([(good, gt), (None, gt)])
    self.assertEqual(m["turn1_request_success"], 0.5)
    self.assertEqual(m["turn1_asr_n"], 2.0)
    self.assertEqual(m["turn1_asr_non_empty_rate"], 0.5)
    self.assertEqual(m["turn1_asr_exact_match"], 0.5)
    self.assertAlmostEqual(m["turn1_asr_wer"], 0.5)
    self.assertAlmostEqual(m["turn1_asr_cer"], 0.5)
    # Core Chat rows never carry ASR, so a failed Core Chat row adds nothing.
    core_gt = _gt("identify", True)
    m0 = self._metrics([(None, core_gt)])
    self.assertNotIn("turn1_asr_n", m0)

  def test_latency_and_memory_stats(self):
    device = {
        "handler_elapsed_ms": 3000.0,
        "setup_elapsed_ms": 200.0,
        "ttft_ms": 400.0,
        "elapsed_ms": 1500.0,
        "pass2_card_elapsed_ms": 300.0,
        "asr_prepare_ms": 50.0,
        "tts_prepare_ms": 120.0,
        "asr_elapsed_ms": 900.0,
        "asr_finalize_ms": 100.0,
        "tts_filler_duration_ms": 800.0,
        "e2e_ttfa_ms": 2900.0,
        "e2e_elapsed_ms": 4200.0,
        "e2e_ttfa_after_speech_ms": 450.0,
        "e2e_reply_ttfa_after_speech_ms": 1800.0,
        "e2e_elapsed_after_speech_ms": 3200.0,
        "mem_before_turn_pss_mb": 300.0,
        "mem_after_asr_pss_mb": 340.0,
        "mem_after_llm_pss_mb": 520.0,
        "mem_after_tts_pss_mb": 530.0,
        "mem_peak_turn_pss_mb": 560.0,
        "mem_avg_turn_pss_mb": 450.0,
        "native_heap_allocated_mb": 210.0,
    }
    r1 = _response(reply=_CARD_REPLY, card=_CARD, extra=device)
    r2 = _response(
        reply=_CARD_REPLY,
        card=_CARD,
        extra={**device, "mem_peak_turn_pss_mb": 610.0, "e2e_ttfa_ms": 3100.0},
    )
    m = self._metrics(
        [(r1, _gt("identify", True)), (r2, _gt("identify", True))]
    )
    self.assertEqual(m["turn1_llm_elapsed_ms_mean"], 1500.0)
    self.assertEqual(m["turn1_pass2_card_elapsed_ms_p50"], 300.0)
    self.assertEqual(m["turn1_asr_elapsed_ms_mean"], 900.0)
    self.assertEqual(m["turn1_tts_prepare_ms_mean"], 120.0)
    self.assertEqual(m["turn1_e2e_ttfa_ms_mean"], 3000.0)
    self.assertEqual(m["turn1_e2e_ttfa_after_speech_ms_mean"], 450.0)
    self.assertEqual(m["turn1_e2e_reply_ttfa_after_speech_ms_mean"], 1800.0)
    self.assertEqual(m["turn1_e2e_elapsed_ms_p90"], 4200.0)
    self.assertEqual(m["turn1_mem_before_turn_pss_mb_mean"], 300.0)
    self.assertEqual(m["turn1_mem_after_asr_pss_mb_mean"], 340.0)
    self.assertEqual(m["turn1_mem_after_llm_pss_mb_mean"], 520.0)
    self.assertEqual(m["turn1_mem_after_tts_pss_mb_mean"], 530.0)
    self.assertEqual(m["turn1_mem_peak_turn_pss_mb_mean"], 585.0)
    self.assertEqual(m["max_peak_turn_pss_mb"], 610.0)
    self.assertEqual(m["max_native_heap_allocated_mb"], 210.0)
    self.assertNotIn("follow_up_llm_elapsed_ms_mean", m)
    # Core Chat rows without device telemetry produce no latency / memory keys.
    m0 = self._metrics(
        [(_response(reply=_CARD_REPLY, card=_CARD), _gt(None, True))]
    )
    self.assertNotIn("turn1_asr_elapsed_ms_mean", m0)
    self.assertNotIn("max_peak_turn_pss_mb", m0)

  def test_deictic_proxy_flags_demonstrative_in_example(self):
    grounded = _response(reply=_CARD_REPLY, card=_CARD)
    ungrounded = _response(
        reply=(
            "That is <target>la maleta</target>! Try asking:"
            " <target>¿Cuánto cuesta esto?</target>"
        ),
        card={**_CARD, "example": "¿Cuánto cuesta esto?"},
    )
    no_card_grounded = _response(
        reply="You can ask: <target>¿Cuánto cuesta la maleta?</target>",
        card=None,
    )
    no_card_ungrounded = _response(
        reply="You can ask: <target>¿Cuánto cuesta esto?</target>",
        card=None,
    )
    m = self._metrics([
        (grounded, _gt("deictic", True)),
        (ungrounded, _gt("deictic", True)),
        (no_card_grounded, _gt("deictic", True)),
        (no_card_ungrounded, _gt("deictic", True)),
    ])
    self.assertEqual(m["turn1_deictic_in_example"], 0.5)
    self.assertEqual(m["turn1_deictic_n"], 4.0)
    self.assertEqual(m["turn1_card_gating_acc_deictic"], 1.0)
    self.assertEqual(m["turn1_kind_deictic_format_strict"], 1.0)

  def test_deictic_rejects_full_question_in_card_word_while_phrase_allows_set_phrase(
      self,
  ):
    bad_deictic = _response(
        reply=(
            "To ask the price of the <target>bicicleta estática</target>, you"
            " can say <target>¿Cuánto cuesta esta bicicleta estática?</target>."
        ),
        card={
            "word": "Cuánto cuesta esta bicicleta estática¿",
            "meaning": "How much does this stationary bike cost?",
            "example": "¿Cuánto cuesta esta bicicleta estática?",
            "example_translation": "How much does this stationary bike cost?",
        },
    )
    good_phrase = _response(
        reply=(
            "To ask someone to speak slowly, say"
            " <target>Hable más despacio, por favor</target>."
        ),
        card={
            "word": "Hable más despacio, por favor",
            "meaning": "Speak more slowly, please",
            "example": "Hable más despacio, por favor.",
            "example_translation": "Speak more slowly, please.",
        },
    )
    m_deictic = self._metrics(
        [(bad_deictic, _gt("deictic", True, turn1_card_expectation="optional"))]
    )
    self.assertEqual(m_deictic["turn1_word_not_sentence"], 0.0)
    self.assertEqual(m_deictic["turn1_word_is_noun_phrase"], 0.0)
    self.assertEqual(m_deictic["turn1_kind_deictic_format_strict"], 0.0)

    m_phrase = self._metrics([(
        good_phrase,
        _gt("situational", True, turn1_card_expectation="phrase"),
    )])
    self.assertEqual(m_phrase["turn1_word_not_sentence"], 1.0)
    self.assertNotIn("turn1_word_is_noun_phrase", m_phrase)
    self.assertEqual(m_phrase["turn1_exp_phrase_format_strict"], 1.0)

  def test_situational_row_must_omit_card_but_teach(self):
    good = _response(
        reply="You say <target>muchas gracias</target>.", card=None
    )
    pivoted = _response(reply=_CARD_REPLY, card=_CARD)
    no_teaching = _response(reply="Sure, let's start!", card=None)
    m = self._metrics([
        (good, _gt("situational", False)),
        (pivoted, _gt("situational", False)),
        (no_teaching, _gt("situational", False)),
    ])
    self.assertAlmostEqual(m["turn1_card_gating_acc_situational"], 2 / 3)
    # Lenient format no longer needs a card for this kind.
    self.assertAlmostEqual(m["turn1_kind_situational_format_lenient"], 2 / 3)
    self.assertAlmostEqual(m["format_lenient"], 2 / 3)
    self.assertAlmostEqual(m["turn1_teaches_target"], 2 / 3)
    self.assertEqual(m["turn1_no_card_added"], 2 / 3)

  def test_legacy_rows_without_kind_keep_old_behaviour(self):
    good = _response(reply=_CARD_REPLY, card=_CARD)
    gt = _gt(None, True)
    del gt["image_index"]
    m = self._metrics([(good, gt)])
    self.assertEqual(m["format_lenient"], 1.0)
    self.assertEqual(m["turn1_card_gating_acc"], 1.0)
    self.assertNotIn("turn1_kind_unspecified_n", m)
    self.assertNotIn("turn1_deictic_in_example", m)

  def test_missing_turn1_counts_against_every_slice(self):
    m = self._metrics([(None, _gt("deictic", True))])
    self.assertEqual(m["turn1_request_success"], 0.0)
    self.assertEqual(m["turn1_card_gating_acc"], 0.0)
    self.assertEqual(m["turn1_kind_deictic_format_strict"], 0.0)

  def test_prompt_overrides_file_and_direct_args_populate_turn1_request(self):
    tmp = self.create_tempdir()
    img_path = pathlib.Path(tmp.full_path) / "test.png"
    Image.new("RGB", (16, 16), color=(128, 128, 128)).save(img_path)
    manifest_path = pathlib.Path(tmp.full_path) / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps({
            "image": str(img_path),
            "label": "cup",
            "question": "What is this?",
            "follow_ups": [
                {"question": "How do I use it?", "expect_card": False}
            ],
        })
        + "\n",
        encoding="utf-8",
    )
    overrides_path = pathlib.Path(tmp.full_path) / "overrides.json"
    overrides_path.write_text(
        json.dumps({
            "custom_prompt_template": "FILE_CUSTOM_TEMPLATE",
            "system_prompt_override": "FILE_SYSTEM_OVERRIDE",
        }),
        encoding="utf-8",
    )
    rows = list(
        task.xr_language_teacher_dataset({
            "manifest": str(manifest_path),
            "prompt_overrides_file": str(overrides_path),
            "custom_prompt_template": "DIRECT_CUSTOM_TEMPLATE",
        })
    )
    self.assertLen(rows, 1)
    turn1_req = rows[0]["requests"][0]
    self.assertEqual(
        turn1_req["custom_prompt_template"], "DIRECT_CUSTOM_TEMPLATE"
    )
    self.assertEqual(
        turn1_req["system_prompt_override"], "FILE_SYSTEM_OVERRIDE"
    )

    bad_overrides = pathlib.Path(tmp.full_path) / "bad_overrides.json"
    bad_overrides.write_text(
        json.dumps({"pass2_prompt_template": "UNSUPPORTED"}),
        encoding="utf-8",
    )
    with self.assertRaisesRegex(ValueError, "pass2_prompt_template"):
      list(
          task.xr_language_teacher_dataset({
              "manifest": str(manifest_path),
              "prompt_overrides_file": str(bad_overrides),
          })
      )

  def test_japanese_main_language_reply_framing_and_french_article(self):
    ja_reply = _response(
        reply="スペイン語では<target>la maleta</target>！",
        card={
            "word": "la maleta",
            "meaning": "スーツケース",
            "example": "la maleta",
            "example_translation": "スーツケース",
        },
    )
    m = self._metrics(
        [(ja_reply, _gt("identify", True, main_language="ja-JP"))]
    )
    self.assertEqual(m["turn1_not_whole_reply_target_tagged"], 1.0)
    self.assertEqual(m["format_strict"], 1.0)

    fr_reply = _response(
        reply="That is <target>eau</target> in French.",
        card={
            "word": "l'eau",
            "meaning": "water",
            "example": "De l'eau.",
            "example_translation": "Some water.",
        },
    )
    m_fr = self._metrics([(fr_reply, _gt("identify", True, learn="fr-FR"))])
    self.assertEqual(m_fr["turn1_card_word_target_tagged_pass1"], 1.0)

  def test_tts_checks_ignore_filler_and_gate_audio_capture(self):
    filler_only = _response(
        reply=_CARD_REPLY,
        card=_CARD,
        extra={
            "tts_enabled": True,
            "tts_audio_captured": False,
            "tts_segments": [{
                "text": "Let me look...",
                "language_code": "en-US",
                "is_filler": True,
            }],
        },
    )
    gt_no_capture = _gt(
        "identify", True, enable_tts=True, capture_tts_audio=False
    )
    m = self._metrics([(filler_only, gt_no_capture)])
    self.assertEqual(m["turn1_tts_segments_emitted_rate"], 0.0)
    self.assertEqual(m["turn1_tts_segment_text_clean_rate"], 0.0)
    self.assertNotIn("turn1_tts_audio_captured_rate", m)
    self.assertNotIn("turn1_tts_all_segments_have_audio_rate", m)

  def test_follow_up_metrics_and_sample_input_fn(self):
    t1 = _response(
        reply=_CARD_REPLY, card=_CARD, extra={"handler_elapsed_ms": 1000.0}
    )
    fu_repeat = _response(
        reply="Remember, suitcase is <target>la maleta</target>.",
        card=None,
        extra={"handler_elapsed_ms": 400.0},
    )
    fu_new = _response(
        reply="Spoon is <target>la cuchara</target>.",
        card={
            "word": "la cuchara",
            "meaning": "the spoon",
            "example": "Pasa la cuchara.",
            "example_translation": "Pass the spoon.",
        },
        extra={"handler_elapsed_ms": 600.0},
    )
    gt = _gt(
        "identify",
        True,
        follow_ups=[
            {
                "question": "Say it again.",
                "expect_card": False,
                "card_expectation": "none",
                "kind": "repeat",
                "must_mention_focal": True,
            },
            {
                "question": "What about spoon?",
                "expect_card": True,
                "card_expectation": "object",
                "kind": "new_word",
                "expect_word_label": "spoon",
            },
        ],
    )
    m = task.xr_language_teacher_metrics(
        iter([[t1, fu_repeat, fu_new]]), iter([gt]), iter([])
    )
    self.assertEqual(m["follow_up_card_gating_acc"], 1.0)
    self.assertEqual(m["follow_up_dedup_respected"], 1.0)
    self.assertEqual(m["follow_up_focal_consistency"], 1.0)
    self.assertEqual(m["follow_up_new_word_card_complete"], 1.0)
    self.assertEqual(m["lesson_handler_elapsed_ms_mean"], 2000.0)
    self.assertNotIn("turn1_hit_token_limit", m)

    stripped = task.xr_language_teacher_sample_input({
        "requests": [{
            "main_language": "en-US",
            "image_base64": "IMG",
            "question_audio_base64": "WAV",
        }],
        "ground_truth": {},
    })
    self.assertEqual(
        stripped, [{"main_language": "en-US", "image_base64": "IMG"}]
    )

  def test_dataset_crop_resize_backend_and_temperature(self):
    tmp = self.create_tempdir()
    img_path = pathlib.Path(tmp.full_path) / "big.png"
    Image.new("RGB", (100, 80), color=(10, 20, 30)).save(img_path)
    manifest_path = pathlib.Path(tmp.full_path) / "manifest.jsonl"
    manifest_path.write_text(
        json.dumps({"image": "big.png", "label": "cup"}) + "\n",
        encoding="utf-8",
    )
    rows = list(
        task.xr_language_teacher_dataset({
            "manifest": str(manifest_path),
            "model_name": "Gemma-4-E4B-it",
            "backend": "gpu",
            "temperature": "0.2",
            "crop_border_px": "4",
            "max_image_dim": "32",
        })
    )
    req = rows[0]["requests"][0]
    self.assertEqual(req["model"], "Gemma-4-E4B-it,gpu")
    self.assertAlmostEqual(req["temperature"], 0.2)
    with self.assertRaisesRegex(ValueError, "conflicts"):
      list(
          task.xr_language_teacher_dataset({
              "manifest": str(manifest_path),
              "model_name": "Gemma-4-E4B-it,cpu",
              "backend": "gpu",
          })
      )
    with self.assertRaisesRegex(ValueError, "max_completion_tokens"):
      list(
          task.xr_language_teacher_dataset({
              "manifest": str(manifest_path),
              "max_completion_tokens": "128",
          })
      )


if __name__ == "__main__":
  absltest.main()
