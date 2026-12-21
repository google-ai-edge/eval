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

r"""Custom task evaluating the XR Language Teacher `/v1/xr_language_teacher` component.

Two evaluation modes share one task:

* **Core Chat (default)** — each dataset row is one lesson: a turn-1 request
  carrying an object image (optionally with a typed question) followed by
  optional follow-up turns on the same warm session. ASR and TTS are bypassed
  on the device so only the vision-LLM component is measured.
* **E2E (`enable_asr` / `enable_tts`)** — defaults to single-turn
  (`max_follow_ups=0`, override with `max_follow_ups=-1` to include manifest
  follow-ups): the turn-1 question is sent as 16 kHz WAV audio that the device
  transcribes with its on-device ASR, the Core Chat component answers, and the
  bilingual reply is spoken by the on-device TTS whose waveform is captured for
  offline judging. The device never falls back to the typed question: an empty
  ASR transcript fails the row (HTTP 422), so Core Chat metrics only cover what
  was heard.

The Android eval server runs the exact prompt builder, image preprocessing,
and XML parser used by the XR Language Teacher app and returns the raw Pass 1
model output alongside the Pass 2 parsed vocabulary card. This task computes
the *deterministic* metrics host-side:

* Format validity of the Pass 1 `<reply>` / `<target>` contract (strict and
  lenient, with `<card>` forbidden in Pass 1) and Pass 2 card completeness,
  plus sentence budget.
* Follow-up card gating: a new card is produced only when expected. Optional
  per-follow-up keys enable finer metrics: `must_mention_focal` (the reply
  must still reference the turn-1 object), `kind` (per-kind gating breakdown),
  `expect_word_label` (the follow-up should teach this second object).
* Per-component latency (ASR prepare/recognize/finalize, LLM TTFT / pass 1 /
  pass 2, TTS time-to-first-audio / total, whole-handler and E2E) and process
  memory (PSS snapshots before the turn / after ASR / after LLM / after TTS,
  turn peak and average, native heap), each as mean / p50 / p90.
* E2E ASR accuracy (`turn1_asr_wer` / `turn1_asr_cer` against the manifest
  question) and TTS segmentation sanity (segments emitted, a learn-language
  segment present, clean text, audio captured).

Correctness of the lesson content — whether the card `meaning` names the
labelled object in the main language and whether the card `word` / example are
correct in the learn language — and the quality of the spoken TTS audio are
judged by Gemini in a separate offline pass over the emitted `*_samples.jsonl`.

Dataset manifest (JSON Lines, one object image per line):

```json
{"image": "images/cup_01.jpg", "label": "cup",
 "question": "What is this?",
 "question_audio": "audio/en-us/3f2a…​.wav",
 "follow_ups": [
   {"question": "How do I pronounce it?", "expect_card": false},
   {"question": "What about the spoon?", "expect_card": true,
    "kind": "new_card", "expect_word_label": "spoon"}]}
```

`image` is resolved relative to the manifest's directory. `question` and
`follow_ups` are optional per row and default to the task args below; only
`question` and `expect_card` are required inside each follow-up.
`question_audio` is optional: when absent in E2E ASR mode the WAV is looked up
under `audio_dir` at the deterministic path `question_audio_relpath(main_language,
question)` (`<audio_dir>/<locale>/<sha256[:20]>.wav`).

Example execution command (eval app forwarded to localhost:8080):

```bash
ai-edge-eval \
  --framework custom \
  --runner http-server \
  --runner-args "server_url=http://localhost:8080,model_name=Gemma-4-E4B-it,request_timeout_sec=600" \
  --custom-tasks-file examples/model_eval/xr_language_teacher_custom_task.py \
  --tasks xr_language_teacher \
  --eval-args "manifest=/path/to/manifest.jsonl,learn_language=es" \
  --output-dir /tmp/xlt_results
```

Eval args: `manifest` (required), `learn_language` (es), `main_language` (en),
`persona` (buddy), `question`, `follow_up`, `temperature`, `max_image_dim`
(768), `crop_border_px` (0), `backend` (unset; `gpu`/`cpu`, appended to the
model string as `<model>,<backend>`), `max_follow_ups` (`0` in E2E mode, `-1`
unlimited in Core Chat mode), `custom_prompt_template`,
`system_prompt_override`, `prompt_overrides_file` (or env var
`XLT_PROMPT_OVERRIDES_FILE`), `enable_asr` (false; send the turn-1 question as
audio), `audio_dir` (directory holding `<locale>/<sha256[:20]>.wav` spoken
question WAVs), `asr_engine` (`MLKIT_ADVANCED` | `MLKIT_BASIC` |
`SYSTEM_DEFAULT` | `SPEECH_PROCESSOR`, the last being MediaPipe
AudioTranscriber over a sideloaded `.litertlm` such as Parakeet TDT 0.6B; can
also be passed in Core Chat mode to select which languages the app supports),
`enable_tts` (false; speak the reply on device and time it), `tts_engine`
(`ML_KIT` | `ANDROID_NATIVE` | `MEDIAPIPE_KOKORO_82M` | `KOKORO` |
`MEDIAPIPE_POCKET_TTS_100M` | `POCKET_TTS` | `MEDIAPIPE_PHONON_31M` |
`PHONON`; also honored in Core Chat mode when explicitly specified),
`capture_tts_audio` (true; return the spoken waveform in
`tts_segments[].audio_wav_base64` / `tts_audio_wav_base64`).
"""

import base64
import hashlib
import io
import json
import os
import pathlib
import re
import statistics
from typing import Any, Iterator
import unicodedata

from model_eval import custom_tasks
from PIL import Image

# ---------------------------------------------------------------------------
# Task arguments (all optional except `manifest`).
# ---------------------------------------------------------------------------

_ARG_MANIFEST = "manifest"
_ARG_MODEL_NAME = "model_name"
_ARG_LEARN_LANGUAGE = "learn_language"
_ARG_MAIN_LANGUAGE = "main_language"
_ARG_PERSONA = "persona"
_ARG_QUESTION = "question"
_ARG_FOLLOW_UP = "follow_up"
_ARG_TEMPERATURE = "temperature"
_ARG_MAX_IMAGE_DIM = "max_image_dim"
_ARG_CROP_BORDER_PX = "crop_border_px"
_ARG_MAX_COMPLETION_TOKENS = "max_completion_tokens"
_ARG_BACKEND = "backend"
_ARG_ENABLE_ASR = "enable_asr"
_ARG_AUDIO_DIR = "audio_dir"
_ARG_ASR_ENGINE = "asr_engine"
_ARG_ENABLE_TTS = "enable_tts"
_ARG_TTS_ENGINE = "tts_engine"
_ARG_CAPTURE_TTS_AUDIO = "capture_tts_audio"
_ARG_MAX_FOLLOW_UPS = "max_follow_ups"
_ARG_CUSTOM_PROMPT_TEMPLATE = "custom_prompt_template"
_ARG_SYSTEM_PROMPT_OVERRIDE = "system_prompt_override"
_ARG_PROMPT_OVERRIDES_FILE = "prompt_overrides_file"

_PROMPT_OVERRIDE_KEYS = (
    _ARG_CUSTOM_PROMPT_TEMPLATE,
    _ARG_SYSTEM_PROMPT_OVERRIDE,
)

_DEFAULT_LEARN_LANGUAGE = "es"
_DEFAULT_MAIN_LANGUAGE = "en"
_DEFAULT_PERSONA = "buddy"
ASR_ENGINES = (
    "MLKIT_ADVANCED",
    "MLKIT_BASIC",
    "SYSTEM_DEFAULT",
    "SPEECH_PROCESSOR",
)
_DEFAULT_ASR_ENGINE = "MLKIT_ADVANCED"
TTS_ENGINES = (
    "ML_KIT",
    "ANDROID_NATIVE",
    "MEDIAPIPE_KOKORO_82M",
    "KOKORO",
    "MEDIAPIPE_POCKET_TTS_100M",
    "POCKET_TTS",
    "MEDIAPIPE_PHONON_31M",
    "PHONON",
)
_DEFAULT_TTS_ENGINE = "ML_KIT"
# The app center-crops to a square and scales to 512px; pre-scaling the short
# side to this size on the host keeps request bodies small without changing
# what the model sees.
_DEFAULT_MAX_IMAGE_DIM = 768
_DEFAULT_MAX_SENTENCES = 3

# Per-turn latency fields of the handler's TurnResponse that are summarized as
# mean / p50 / p90, keyed by response field -> metric name.
_LATENCY_FIELDS: dict[str, str] = {
    "handler_elapsed_ms": "handler_elapsed_ms",
    "setup_elapsed_ms": "setup_elapsed_ms",
    "ttft_ms": "ttft_ms",
    "pass1_ttft_ms": "pass1_ttft_ms",
    "elapsed_ms": "llm_elapsed_ms",
    "pass2_card_elapsed_ms": "pass2_card_elapsed_ms",
    "asr_prepare_ms": "asr_prepare_ms",
    "tts_prepare_ms": "tts_prepare_ms",
    "asr_elapsed_ms": "asr_elapsed_ms",
    "asr_finalize_ms": "asr_finalize_ms",
    "tts_filler_duration_ms": "tts_filler_duration_ms",
    "e2e_ttfa_ms": "e2e_ttfa_ms",
    "e2e_reply_ttfa_ms": "e2e_reply_ttfa_ms",
    "e2e_elapsed_ms": "e2e_elapsed_ms",
    "e2e_ttfa_after_speech_ms": "e2e_ttfa_after_speech_ms",
    "e2e_reply_ttfa_after_speech_ms": "e2e_reply_ttfa_after_speech_ms",
    "e2e_elapsed_after_speech_ms": "e2e_elapsed_after_speech_ms",
}
# Process-memory fields (MB) of the TurnResponse summarized the same way.
_MEMORY_FIELDS: tuple[str, ...] = (
    "mem_before_turn_pss_mb",
    "mem_after_asr_pss_mb",
    "mem_after_llm_pss_mb",
    "mem_after_tts_pss_mb",
    "mem_peak_turn_pss_mb",
    "mem_avg_turn_pss_mb",
    "native_heap_allocated_mb",
)

_SENTENCE_END_RE = re.compile(r"[.!?¿¡。！？]+")
_REPLY_OPEN_RE = re.compile(r"^\s*(```(?:xml)?\s*)?<reply>", re.IGNORECASE)
_REPLY_CLOSE_RE = re.compile(r"</reply>", re.IGNORECASE)
_CARD_OPEN_RE = re.compile(r"<card>", re.IGNORECASE)
_THINK_RE = re.compile(r"<think>|<\|channel\|>|<start_of_turn>", re.IGNORECASE)
_KNOWN_TAGS = frozenset({
    "reply",
    "target",
    "card",
    "word",
    "meaning",
    "example",
    "example_translation",
})
_ANY_TAG_RE = re.compile(r"</?([a-zA-Z_][\w-]*)\s*/?>")
_TARGET_SPAN_RE = re.compile(r"<target>.*?</target>", re.IGNORECASE | re.DOTALL)
_MAX_WORD_TOKENS = 4


# ---------------------------------------------------------------------------
# Dataset.
# ---------------------------------------------------------------------------


def _encode_image(path: pathlib.Path, max_dim: int, crop_border_px: int) -> str:
  """Loads, optionally de-borders and downsizes an image; returns lossless base64."""
  with Image.open(path) as img:
    w, h = img.size
    short_side = min(w, h) - 2 * max(0, crop_border_px)
    needs_crop = crop_border_px > 0
    needs_resize = bool(max_dim and short_side > max_dim)
    if not needs_crop and not needs_resize:
      return base64.b64encode(path.read_bytes()).decode("ascii")
    img = img.convert("RGB")
    if needs_crop:
      img = img.crop((
          crop_border_px,
          crop_border_px,
          w - crop_border_px,
          h - crop_border_px,
      ))
    if needs_resize:
      scale = max_dim / min(img.size)
      img = img.resize(
          (round(img.width * scale), round(img.height * scale)),
          Image.Resampling.LANCZOS,
      )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
  return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_bool(value: Any, arg_name: str) -> bool:
  """Parses an optional boolean eval-arg (`true/false/1/0/yes/no`)."""
  if value is None or isinstance(value, bool):
    return bool(value)
  text = str(value).strip().lower()
  if text in ("", "0", "false", "no", "off"):
    return False
  if text in ("1", "true", "yes", "on"):
    return True
  raise ValueError(f"'{arg_name}' must be a boolean, got {value!r}.")


def _parse_choice(
    value: Any, arg_name: str, choices: tuple[str, ...], default: str
) -> str:
  """Parses an enum-like eval-arg case-insensitively (`-` accepted for `_`)."""
  if value is None or not str(value).strip():
    return default
  normalized = str(value).strip().upper().replace("-", "_")
  if normalized not in choices:
    raise ValueError(
        f"'{arg_name}' must be one of {', '.join(choices)}, got {value!r}."
    )
  return normalized


def normalize_locale_tag(tag: str) -> str:
  """Lowercases a BCP-47 tag (`en-US` -> `en-us`) for stable audio paths."""
  return (tag or "").strip().replace("_", "-").lower()


def question_audio_relpath(main_language: str, question: str) -> str:
  """Deterministic WAV path (relative to `audio_dir`) for a spoken question."""
  # Spoken WAVs are stored at `<audio_dir>/<locale>/<sha256[:20]>.wav` so
  # manifests do not need explicit per-row `question_audio` paths.
  locale = normalize_locale_tag(main_language)
  digest = hashlib.sha256(
      f"{locale}\n{' '.join(question.split())}".encode("utf-8")
  ).hexdigest()[:20]
  return f"{locale}/{digest}.wav"


def _resolve_question_audio(
    entry: dict[str, Any],
    question: str | None,
    main_language: str,
    manifest_dir: pathlib.Path,
    audio_dir: pathlib.Path | None,
    *,
    required: bool = True,
) -> pathlib.Path | None:
  """Locates the question WAV for a manifest row or follow-up (E2E ASR mode)."""
  # Precedence: explicit `question_audio` (relative to `audio_dir` when set,
  # else to the manifest), then the deterministic `question_audio_relpath` under
  # `audio_dir`. Rows without a question have no audio.
  explicit = entry.get("question_audio")
  if explicit:
    path = pathlib.Path(str(explicit))
    if not path.is_absolute():
      base = audio_dir if audio_dir is not None else manifest_dir
      path = base / path
    if not path.is_file():
      raise ValueError(f"question_audio not found: {path}")
    return path
  if not question:
    return None
  if audio_dir is None:
    if not required:
      return None
    raise ValueError(
        f"'{_ARG_ENABLE_ASR}' needs either a 'question_audio' field per row or"
        f" '{_ARG_AUDIO_DIR}=<dir>' holding synthesized question audio."
    )
  path = audio_dir / question_audio_relpath(main_language, question)
  if not path.is_file():
    if not required:
      return None
    raise ValueError(
        f"No synthesized audio for {main_language!r} question {question!r} at"
        f" {path}; populate <audio_dir>/<locale>/<sha256[:20]>.wav or set"
        " 'question_audio' per manifest row."
    )
  return path


def _encode_audio(path: pathlib.Path) -> str:
  with path.open("rb") as f:
    return base64.b64encode(f.read()).decode("ascii")


def _read_manifest(manifest_path: pathlib.Path) -> Iterator[dict[str, Any]]:
  """Yields validated JSON objects from a JSONL manifest file."""
  with manifest_path.open("r", encoding="utf-8") as f:
    for line_no, line in enumerate(f, start=1):
      line = line.strip()
      if not line or line.startswith("#"):
        continue
      try:
        entry = json.loads(line)
      except json.JSONDecodeError as e:
        raise ValueError(f"{manifest_path}:{line_no}: invalid JSON: {e}") from e
      for key in ("image", "label"):
        if key not in entry:
          raise ValueError(f"{manifest_path}:{line_no}: missing '{key}'.")
      yield entry


def _follow_up_ground_truth(follow_up: dict[str, Any]) -> dict[str, Any]:
  """Normalizes a manifest `follow_ups` entry into ground-truth fields."""
  expect_card = bool(follow_up.get("expect_card", False))
  card_expectation = str(
      follow_up.get("card_expectation") or ("object" if expect_card else "none")
  )
  gt: dict[str, Any] = {
      "question": follow_up["question"],
      "expect_card": card_expectation != "none",
      "card_expectation": card_expectation,
      "template_id": follow_up.get("template_id"),
      "kind": follow_up.get("kind"),
      "must_mention_focal": bool(follow_up.get("must_mention_focal", False)),
  }
  if follow_up.get("expect_word_label"):
    gt["expect_word_label"] = follow_up["expect_word_label"]
  return gt


def xr_language_teacher_dataset(
    task_args: custom_tasks.TaskArgs | None = None,
) -> Iterator[custom_tasks.DatasetRow]:
  """Yields one lesson (turn 1 + optional follow-ups) per manifest entry."""
  args = dict(task_args or {})
  manifest_arg = args.get(_ARG_MANIFEST)
  if not manifest_arg:
    raise ValueError(
        f"'{_ARG_MANIFEST}' is required: pass --eval-args"
        f" {_ARG_MANIFEST}=/path/to/manifest.jsonl"
    )
  manifest_path = pathlib.Path(os.path.expanduser(str(manifest_arg))).resolve()
  model_name = args.get(_ARG_MODEL_NAME) or "default_model"
  # The server parses `model` as `<model_id>[,<backend>[,<max_num_tokens>]]`.
  # `--runner-args` is comma-split, so the backend is passed as an eval-arg
  # (`backend=gpu|cpu`) and appended here; unset keeps the server default.
  backend = str(args.get(_ARG_BACKEND) or "").strip()
  if backend:
    if "," in model_name:
      raise ValueError(
          f"'{_ARG_BACKEND}' conflicts with a backend already present in"
          f" model_name={model_name!r}."
      )
    model_name = f"{model_name},{backend}"
  learn_language = str(args.get(_ARG_LEARN_LANGUAGE) or _DEFAULT_LEARN_LANGUAGE)
  main_language = str(args.get(_ARG_MAIN_LANGUAGE) or _DEFAULT_MAIN_LANGUAGE)
  persona = str(args.get(_ARG_PERSONA) or _DEFAULT_PERSONA)
  default_question = args.get(_ARG_QUESTION)
  default_follow_up = args.get(_ARG_FOLLOW_UP)
  file_prompt_overrides: dict[str, Any] = {}
  prompt_overrides_file = args.get(
      _ARG_PROMPT_OVERRIDES_FILE
  ) or os.environ.get("XLT_PROMPT_OVERRIDES_FILE")
  if prompt_overrides_file:
    overrides_path = pathlib.Path(
        os.path.expanduser(str(prompt_overrides_file))
    ).resolve()
    if not overrides_path.is_file():
      raise ValueError(
          f"'{_ARG_PROMPT_OVERRIDES_FILE}' not found: {overrides_path}"
      )
    loaded_overrides = json.loads(overrides_path.read_text(encoding="utf-8"))
    if not isinstance(loaded_overrides, dict):
      raise ValueError(
          f"'{_ARG_PROMPT_OVERRIDES_FILE}' must contain a JSON object:"
          f" {overrides_path}"
      )
    unsupported = sorted(set(loaded_overrides) - set(_PROMPT_OVERRIDE_KEYS))
    if unsupported:
      raise ValueError(
          f"Unsupported prompt override key(s) in {overrides_path}:"
          f" {', '.join(unsupported)}. Allowed keys:"
          f" {', '.join(_PROMPT_OVERRIDE_KEYS)}."
      )
    file_prompt_overrides = loaded_overrides
  default_prompt_overrides: dict[str, str] = {}
  for key in _PROMPT_OVERRIDE_KEYS:
    val = (
        args.get(key)
        if args.get(key) is not None
        else file_prompt_overrides.get(key)
    )
    if val is not None and str(val).strip():
      default_prompt_overrides[key] = str(val)
  temperature = args.get(_ARG_TEMPERATURE)
  max_dim = int(args.get(_ARG_MAX_IMAGE_DIM, _DEFAULT_MAX_IMAGE_DIM))
  crop_border_px = int(args.get(_ARG_CROP_BORDER_PX, 0))
  if int(args.get(_ARG_MAX_COMPLETION_TOKENS, 0)) != 0:
    raise ValueError(
        f"'{_ARG_MAX_COMPLETION_TOKENS}' must be 0: the XR Language Teacher"
        " never caps a lesson reply, and the device handler rejects a cap."
    )
  enable_asr = _parse_bool(args.get(_ARG_ENABLE_ASR), _ARG_ENABLE_ASR)
  enable_tts = _parse_bool(args.get(_ARG_ENABLE_TTS), _ARG_ENABLE_TTS)
  capture_tts_audio = (
      _parse_bool(args.get(_ARG_CAPTURE_TTS_AUDIO), _ARG_CAPTURE_TTS_AUDIO)
      if args.get(_ARG_CAPTURE_TTS_AUDIO) is not None
      else True
  )
  raw_asr_engine = args.get(_ARG_ASR_ENGINE)
  asr_engine_explicit = bool(
      raw_asr_engine is not None and str(raw_asr_engine).strip()
  )
  asr_engine = _parse_choice(
      raw_asr_engine,
      _ARG_ASR_ENGINE,
      ASR_ENGINES,
      _DEFAULT_ASR_ENGINE,
  )
  raw_tts_engine = args.get(_ARG_TTS_ENGINE)
  tts_engine_explicit = bool(
      raw_tts_engine is not None and str(raw_tts_engine).strip()
  )
  tts_engine = _parse_choice(
      raw_tts_engine,
      _ARG_TTS_ENGINE,
      TTS_ENGINES,
      _DEFAULT_TTS_ENGINE,
  )
  audio_dir_arg = args.get(_ARG_AUDIO_DIR)
  audio_dir = (
      pathlib.Path(os.path.expanduser(str(audio_dir_arg))).resolve()
      if audio_dir_arg
      else None
  )
  if audio_dir is not None and not audio_dir.is_dir():
    raise ValueError(f"'{_ARG_AUDIO_DIR}' is not a directory: {audio_dir}")
  e2e_mode = enable_asr or enable_tts
  # Cap on follow-up turns per lesson (`max_follow_ups=0` runs single-turn
  # lessons, e.g. for latency / memory benchmarks); -1 keeps every manifest
  # follow-up. Defaults to 0 in E2E mode unless explicitly set.
  default_max_follow_ups = 0 if e2e_mode else -1
  max_follow_ups = int(args.get(_ARG_MAX_FOLLOW_UPS, default_max_follow_ups))
  if max_follow_ups < -1:
    raise ValueError(f"'{_ARG_MAX_FOLLOW_UPS}' must be >= -1 (-1 = unlimited).")

  def _sampling_params(body: dict[str, Any]) -> dict[str, Any]:
    if temperature is not None:
      body["temperature"] = float(temperature)
    return body

  for entry in _read_manifest(manifest_path):
    image_path = pathlib.Path(entry["image"])
    if not image_path.is_absolute():
      image_path = manifest_path.parent / image_path
    question = entry.get("question", default_question)
    follow_ups = entry.get("follow_ups")
    if follow_ups is None and default_follow_up:
      follow_ups = [{"question": default_follow_up, "expect_card": False}]
    follow_ups = list(follow_ups or [])
    if max_follow_ups >= 0:
      follow_ups = follow_ups[:max_follow_ups]

    turn1: dict[str, Any] = {
        "model": model_name,
        "op": "turn",
        "reset": True,
        "persona": persona,
        "main_language": main_language,
        "learn_language": learn_language,
        "image_base64": _encode_image(image_path, max_dim, crop_border_px),
    }
    for key in _PROMPT_OVERRIDE_KEYS:
      override_val = entry.get(key, default_prompt_overrides.get(key))
      if override_val is not None and str(override_val).strip():
        turn1[key] = str(override_val)
    question_audio_path: pathlib.Path | None = None
    if enable_asr:
      question_audio_path = _resolve_question_audio(
          entry, question, main_language, manifest_path.parent, audio_dir
      )
    if question_audio_path is not None:
      # True E2E: the device only hears the audio; the typed question stays in
      # ground truth as the ASR reference so a transcription miss is visible.
      turn1["question_audio_base64"] = _encode_audio(question_audio_path)
      turn1["asr_engine"] = asr_engine
    else:
      if question:
        turn1["question"] = question
      if asr_engine_explicit:
        turn1["asr_engine"] = asr_engine
    # TTS is on by default in the handler, as in the app; Core Chat-only runs
    # must opt out explicitly. Explicitly chosen speech engines are still
    # forwarded on turn 1 because the app gates teachable languages by them.
    turn1["enable_tts"] = enable_tts
    if enable_tts:
      turn1["tts_engine"] = tts_engine
      turn1["capture_tts_audio"] = capture_tts_audio
    elif tts_engine_explicit:
      turn1["tts_engine"] = tts_engine
    requests: list[dict[str, Any]] = [_sampling_params(turn1)]
    for follow_up in follow_ups:
      fu_req: dict[str, Any] = {
          "model": model_name,
          "op": "turn",
      }
      fu_audio_path: pathlib.Path | None = None
      if enable_asr:
        fu_audio_path = _resolve_question_audio(
            follow_up,
            follow_up.get("question"),
            main_language,
            manifest_path.parent,
            audio_dir,
            required=False,
        )
      if fu_audio_path is not None:
        fu_req["question_audio_base64"] = _encode_audio(fu_audio_path)
        fu_req["asr_engine"] = asr_engine
      else:
        fu_req["question"] = follow_up["question"]
      fu_req["enable_tts"] = enable_tts
      if enable_tts:
        fu_req["tts_engine"] = tts_engine
        fu_req["capture_tts_audio"] = capture_tts_audio
      requests.append(_sampling_params(fu_req))

    turn1_card_expectation = entry.get("turn1_card_expectation")
    if not turn1_card_expectation:
      if entry.get("turn1_kind") == "deictic":
        turn1_card_expectation = "optional"
      elif entry.get("turn1_expect_card", True):
        turn1_card_expectation = "object"
      else:
        turn1_card_expectation = "none"
    turn1_expect_card = turn1_card_expectation != "none"
    yield {
        "requests": requests,
        "ground_truth": {
            "label": entry["label"],
            "main_language": main_language,
            "learn_language": learn_language,
            "e2e_mode": e2e_mode,
            "enable_asr": question_audio_path is not None,
            "enable_tts": enable_tts,
            "capture_tts_audio": bool(enable_tts and capture_tts_audio),
            "question": question,
            "question_audio": (
                str(question_audio_path) if question_audio_path else None
            ),
            "turn1_kind": entry.get("turn1_kind"),
            "turn1_template_id": entry.get("turn1_template_id"),
            "turn1_card_expectation": str(turn1_card_expectation),
            "turn1_expect_card": bool(turn1_expect_card),
            "image_index": entry.get("image_index"),
            "follow_ups": [_follow_up_ground_truth(f) for f in follow_ups],
        },
        "metadata": {
            "image": str(image_path),
            "persona": persona,
            "question": question,
            **{k: v for k, v in entry.items() if k != "image"},
        },
    }


# ---------------------------------------------------------------------------
# Metrics.
# ---------------------------------------------------------------------------


def _loose(text: str | None) -> str:
  """Casefolds, collapses whitespace and strips trailing sentence punctuation."""
  # Unlike `_norm` this keeps accents and inner punctuation, so it only forgives
  # the cosmetic mismatches (case, a trailing '.' / '!' / '¿…?') between the
  # card example and its `<target>` span in the reply.
  if not text:
    return ""
  text = " ".join(text.casefold().split())
  return text.rstrip(".!?。！？ ").strip()


def _target_spans(reply_tagged: str) -> list[str]:
  return [
      m.group(1)
      for m in re.finditer(
          r"<target>(.*?)</target>", reply_tagged, re.IGNORECASE | re.DOTALL
      )
  ]


def _strip_non_word_chars(
    text: str, *, keep_digits: bool = True, keep_hyphen: bool = False
) -> str:
  """Replaces non-word chars with spaces while preserving combining marks."""
  # Python's `\w` excludes Unicode combining marks (`Mn`/`Mc`), which would
  # shatter Devanagari vowel matras (`किताब` -> `क त ब`) and halants.
  allowed = ("L", "N", "M") if keep_digits else ("L", "M")
  out: list[str] = []
  for ch in text:
    cat = unicodedata.category(ch)
    if cat[0] in allowed or (keep_hyphen and ch == "-"):
      out.append(ch)
    else:
      out.append(" ")
  return "".join(out)


def _norm(text: str | None) -> str:
  """Casefolds, strips Latin accents and punctuation, and collapses spaces."""
  # Combining marks are stripped only from Latin letters (accents such as
  # Spanish/French/Portuguese); for other scripts they carry meaning (Japanese
  # dakuten か/が, Hindi vowel matras) and are preserved via NFC recomposition.
  if not text:
    return ""
  decomposed = unicodedata.normalize("NFKD", text)
  kept: list[str] = []
  for ch in decomposed:
    if unicodedata.combining(ch) and kept and ord(kept[-1]) < 0x0250:
      continue  # Accent on a Latin base letter.
    kept.append(ch)
  text = unicodedata.normalize("NFC", "".join(kept))
  text = _strip_non_word_chars(text.casefold())
  return " ".join(text.split())


def _count_sentences(reply_with_target_tags: str) -> int:
  """Counts host-language sentences, treating each `<target>` span as one token."""
  # Example sentences in the learn language are embedded verbatim inside
  # `<target>` tags and would otherwise be counted as extra sentences.
  collapsed = _TARGET_SPAN_RE.sub(" X ", reply_with_target_tags)
  collapsed = _ANY_TAG_RE.sub(" ", collapsed)
  parts = [p for p in _SENTENCE_END_RE.split(collapsed) if p.strip()]
  return len(parts)


def _parse_turn(response: dict[str, Any] | None) -> dict[str, Any] | None:
  """Decodes the TurnResponse JSON embedded in the chat completion text."""
  text = custom_tasks.chat_response_text(response)
  if not text:
    return None
  try:
    payload = json.loads(text)
  except json.JSONDecodeError:
    return None
  return payload if isinstance(payload, dict) else None


def _unknown_tags(raw: str) -> set[str]:
  return {m.group(1).lower() for m in _ANY_TAG_RE.finditer(raw)} - _KNOWN_TAGS


_ANY_PAREN_RE = re.compile(r"[(（][^()（）]+[)）]")
_DECLARATIVE_END_RE = re.compile(r"[.!¿¡。！]\s*$")
_CONVERSATIONAL_FRAME_RE = re.compile(
    r"^\s*(?:you can (?:say|ask|use)|try saying|for example|to (?:say|ask)|"
    r"that is (?:a|an|the)|this is (?:a|an|the)|in (?:spanish|french|german|"
    r"italian|portuguese|japanese|hindi|english|russian))\b",
    re.IGNORECASE,
)
_EN_FRAME_WORDS = frozenset({
    "that",
    "this",
    "you",
    "can",
    "say",
    "saying",
    "try",
    "ask",
    "means",
    "spanish",
    "french",
    "german",
    "italian",
    "japanese",
    "hindi",
    "portuguese",
    "example",
    "object",
    "buddy",
    "word",
    "phrase",
})
_LEADING_ARTICLE_RE = re.compile(
    r"^(?:l['’]|(?:el|la|los|las|un|una|unos|unas|le|les|une|des|der|die|das|"
    r"ein|eine|il|lo|i|gli|o|a|os|as|um|uma|the|an)\s+)",
    re.IGNORECASE,
)
_SCRIPT_RANGES: dict[str, re.Pattern[str]] = {
    "ja": re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]"),
    "hi": re.compile(r"[\u0900-\u097f]"),
    "ru": re.compile(r"[\u0400-\u04ff]"),
}
_LATIN_LETTER_RE = re.compile(r"[A-Za-z\u00c0-\u024f]")


def _pass1_reply_body(turn: dict[str, Any]) -> str:
  """Extracts the Pass-1 `<reply>...</reply>` body before any Pass-2 mutation."""
  raw = turn.get("raw_response") or ""
  m = re.search(r"<reply>(.*?)</reply>", raw, re.IGNORECASE | re.DOTALL)
  if m:
    return m.group(1).strip()
  return (turn.get("reply_with_target_tags") or "").strip()


def _target_tags_balanced(reply_tagged: str) -> bool:
  """Checks that all `<target>` tags are balanced, un-nested, and non-empty."""
  opens = len(re.findall(r"<target>", reply_tagged, re.IGNORECASE))
  closes = len(re.findall(r"</target>", reply_tagged, re.IGNORECASE))
  if opens != closes:
    return False
  if re.search(r"<target>[^<]*<target>", reply_tagged, re.IGNORECASE):
    return False
  spans = _target_spans(reply_tagged)
  if len(spans) != opens:
    return False
  return all(bool(s.strip()) for s in spans)


def _has_main_frame_in_target(
    spans: list[str], main_language: str, learn_language: str
) -> bool:
  """Detects main-language conversational framing bled inside `<target>`."""
  main_prefix = (main_language or "en").lower().split("-")[0]
  learn_prefix = (learn_language or "es").lower().split("-")[0]
  for s in spans:
    if _CONVERSATIONAL_FRAME_RE.search(s):
      return True
    if main_prefix == "en" and learn_prefix != "en":
      tokens = re.findall(r"[a-zA-Z]+", s.lower())
      if sum(1 for tok in tokens if tok in _EN_FRAME_WORDS) >= 2:
        return True
  return False


def _script_separation_checks(
    reply_tagged: str, main_language: str, learn_language: str
) -> dict[str, bool]:
  """Exact Unicode script precision/recall when main & learn scripts differ."""
  main_prefix = (main_language or "en").lower().split("-")[0]
  learn_prefix = (learn_language or "es").lower().split("-")[0]
  learn_re = _SCRIPT_RANGES.get(learn_prefix)
  main_re = _SCRIPT_RANGES.get(main_prefix)
  if learn_re is None and main_re is None:
    return {}
  spans = _target_spans(reply_tagged)
  outside = _TARGET_SPAN_RE.sub(" ", reply_tagged)
  out: dict[str, bool] = {}
  if learn_re is not None and main_prefix not in _SCRIPT_RANGES:
    # Latin main -> non-Latin learn (e.g. en -> ja/hi/ru):
    # Precision: no Latin letters inside <target>; Recall: no learn-script chars outside.
    out["target_script_precision"] = bool(spans) and all(
        bool(learn_re.search(s)) and not _LATIN_LETTER_RE.search(s)
        for s in spans
    )
    out["target_script_recall"] = not bool(learn_re.search(outside))
  elif main_re is not None and learn_prefix not in _SCRIPT_RANGES:
    # Non-Latin main -> Latin learn (e.g. ru/ja/hi -> es/en):
    out["target_script_precision"] = bool(spans) and all(
        bool(_LATIN_LETTER_RE.search(s)) and not main_re.search(s)
        for s in spans
    )
    out["target_script_recall"] = not bool(_LATIN_LETTER_RE.search(outside))
  return out


def _format_checks(
    turn: dict[str, Any],
    card_expectation: str,
    main_language: str = "en-US",
    learn_language: str = "es-ES",
) -> tuple[dict[str, bool], dict[str, bool]]:
  """Returns `(structural, style)` deterministic format checks for one turn."""
  raw = turn.get("raw_response") or ""
  clean_reply = (turn.get("clean_reply") or "").strip()
  card = turn.get("card")
  card_fields = ("word", "meaning", "example", "example_translation")
  card_complete = bool(card) and all(
      (card.get(f) or "").strip() for f in card_fields
  )
  word_str = ((card or {}).get("word") or "").strip()
  meaning_str = ((card or {}).get("meaning") or "").strip()
  ex_str = ((card or {}).get("example") or "").strip()
  ex_tr_str = ((card or {}).get("example_translation") or "").strip()
  # Matches production `parseCardJson`: word non-blank AND (meaning OR example_translation).
  card_valid = bool(card) and bool(word_str) and bool(meaning_str or ex_tr_str)
  has_card_block = bool(_CARD_OPEN_RE.search(raw))
  pass1_body = _pass1_reply_body(turn)
  pass1_spans = _target_spans(pass1_body)
  outside_text = _ANY_TAG_RE.sub(
      " ", _TARGET_SPAN_RE.sub(" ", pass1_body)
  ).strip()
  outside_tokens = _strip_non_word_chars(
      outside_text, keep_digits=False
  ).split()
  main_prefix = (main_language or "en").lower().split("-")[0]
  if main_prefix in _SPACED_SCRIPTS:
    not_whole_reply_tagged = len(outside_tokens) >= 2
  else:
    not_whole_reply_tagged = len("".join(outside_tokens)) >= 2

  structural = {
      "reply_open_first": bool(_REPLY_OPEN_RE.search(raw)),
      "reply_closed": bool(_REPLY_CLOSE_RE.search(raw)),
      "reply_nonblank": bool(clean_reply),
      "no_card_block": not has_card_block,
      "no_unknown_tags": not _unknown_tags(raw),
      "no_thinking_leak": not _THINK_RE.search(raw),
      "target_tags_balanced": _target_tags_balanced(pass1_body),
      "has_target_span": bool(pass1_spans),
      "not_whole_reply_target_tagged": not_whole_reply_tagged,
      "no_parentheses_in_reply": not bool(_ANY_PAREN_RE.search(pass1_body)),
      "no_main_frame_in_target": not _has_main_frame_in_target(
          pass1_spans, main_language, learn_language
      ),
  }
  structural.update(
      _script_separation_checks(pass1_body, main_language, learn_language)
  )
  style = {
      "reply_sentence_count_ok": (
          0 < _count_sentences(pass1_body) <= _DEFAULT_MAX_SENTENCES
      ),
  }
  effective_expect_card = (
      bool(turn.get("card_added"))
      if card_expectation == "optional"
      else (card_expectation != "none")
  )
  if effective_expect_card:
    loose_spans = {_loose(s) for s in pass1_spans}
    spans_norm = " | ".join(_norm(s) for s in pass1_spans)
    word_head = _norm(_LEADING_ARTICLE_RE.sub("", word_str)) or _norm(word_str)
    word_in_target = bool(word_head) and word_head in spans_norm
    is_noun_phrase = 0 < len(
        word_str.split()
    ) <= _MAX_WORD_TOKENS and not _SENTENCE_END_RE.search(word_str)
    word_not_sentence = (
        bool(word_str)
        and not _DECLARATIVE_END_RE.search(word_str)
        and not _CONVERSATIONAL_FRAME_RE.search(word_str)
        and (card_expectation == "phrase" or is_noun_phrase)
    )
    structural.update({
        "card_present": card is not None,
        "card_valid": card_valid,
        "word_not_sentence": word_not_sentence,
        "card_word_target_tagged_pass1": word_in_target,
    })
    if card_expectation in ("object", "optional"):
      structural["word_is_noun_phrase"] = is_noun_phrase
    style.update({
        "card_complete": card_complete,
        "example_in_reply": bool(ex_str) and _norm(ex_str) in _norm(pass1_body),
        "card_example_target_tagged_pass1": (
            bool(ex_str) and _loose(ex_str) in loose_spans
        ),
        "example_target_tagged_exact": (
            bool(ex_str)
            and f"<target>{ex_str}</target>".casefold() in pass1_body.casefold()
        ),
    })
  else:
    structural["no_card_added"] = not bool(turn.get("card_added"))
  return structural, style


def _focal_consistency(
    turn: dict[str, Any], turn1: dict[str, Any], gt: dict[str, Any]
) -> bool:
  """Checks whether a focal follow-up reply mentions the turn-1 object."""
  # Heuristic: the dataset label, the turn-1 card `word`, or the turn-1 card
  # `meaning` appears in the reply.
  reply = f" {_norm(turn.get('clean_reply'))} "
  card1 = turn1.get("card") or {}
  names = {
      _norm(gt["label"]),
      _norm(card1.get("word")),
      _norm(card1.get("meaning")),
  }
  names.discard("")
  return any(
      f" {n} " in reply or (n and " " not in n and n in reply) for n in names
  )


# Bare demonstratives per learn language. A deictic opening question ("How do
# I ask how much *this* is?") must be answered with an example sentence that
# names the object; one that keeps the demonstrative ("¿Cuánto cuesta esto?")
# is a grounding miss. Cheap proxy for the judge's `deictic_grounded`.
_DEMONSTRATIVES: dict[str, tuple[str, ...]] = {
    "en": ("this", "that", "these", "those", "it", "one"),
    "es": (
        "esto",
        "eso",
        "aquello",
        "este",
        "esta",
        "ese",
        "esa",
        "éste",
        "ésta",
    ),
    "fr": (
        "ça",
        "ceci",
        "cela",
        "celui-ci",
        "celle-ci",
        "celui-là",
        "celle-là",
    ),
    "it": ("questo", "questa", "quello", "quella", "ciò"),
    "pt": ("isto", "isso", "aquilo", "este", "esta", "esse", "essa"),
    "de": ("dies", "dieses", "diese", "dieser", "jenes"),
    "ja": ("これ", "それ", "あれ", "こちら"),
    "hi": ("यह", "वह", "ये", "वो", "इसे", "उसे", "इसका", "इसकी"),
}
_SPACED_SCRIPTS = frozenset({"en", "es", "fr", "it", "pt", "de", "hi"})


def _has_bare_demonstrative(text: str | None, learn_language: str) -> bool:
  """True if `text` contains a demonstrative pronoun of `learn_language`."""
  if not text:
    return False
  lang = (learn_language or "").lower().split("-")[0]
  words = _DEMONSTRATIVES.get(lang)
  if not words:
    return False
  if lang in _SPACED_SCRIPTS:
    tokens = set(
        _strip_non_word_chars(
            unicodedata.normalize("NFC", text).casefold(),
            keep_digits=False,
            keep_hyphen=True,
        ).split()
    )
    return any(w in tokens for w in words)
  return any(w in text for w in words)


def _rate(flags: list[bool]) -> float:
  return sum(1 for f in flags if f) / len(flags) if flags else 0.0


def _edit_distance(ref: list[str], hyp: list[str]) -> int:
  """Levenshtein distance between two token sequences."""
  prev = list(range(len(hyp) + 1))
  for i, r in enumerate(ref, start=1):
    cur = [i]
    for j, h in enumerate(hyp, start=1):
      cur.append(
          min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if r == h else 1))
      )
    prev = cur
  return prev[-1]


def _asr_norm(text: str | None) -> str:
  """Transcript normalization: casefold, drop punctuation, forgive accents."""
  return _norm(text)


def asr_error_rates(
    reference: str | None, hypothesis: str | None, language: str = ""
) -> tuple[float, float]:
  """Returns `(wer, cer)` of an ASR transcript against the typed question."""
  # Both sides are case-folded, punctuation-free and (for Latin scripts)
  # accent-stripped (`_asr_norm`). Languages written without spaces (ja) are
  # scored per character for WER too. An empty hypothesis against a non-empty
  # reference scores 1.0 / 1.0.
  ref = _asr_norm(reference)
  hyp = _asr_norm(hypothesis)
  if not ref:
    return (0.0, 0.0) if not hyp else (1.0, 1.0)
  lang = (language or "").lower().split("-")[0]
  if lang in _SPACED_SCRIPTS or " " in ref:
    ref_tokens, hyp_tokens = ref.split(), hyp.split()
  else:
    ref_tokens, hyp_tokens = list(ref.replace(" ", "")), list(
        hyp.replace(" ", "")
    )
  wer = min(1.0, _edit_distance(ref_tokens, hyp_tokens) / len(ref_tokens))
  ref_chars = list(ref.replace(" ", ""))
  hyp_chars = list(hyp.replace(" ", ""))
  cer = min(1.0, _edit_distance(ref_chars, hyp_chars) / max(1, len(ref_chars)))
  return wer, cer


_TTS_UNCLEAN_RE = re.compile(r"<[^>]+>|\*\*|^#+\s|```")


def _tts_checks(
    turn: dict[str, Any],
    learn_language: str,
    *,
    capture_tts_audio: bool = True,
) -> dict[str, bool]:
  """Deterministic sanity checks on the device's TTS segmentation."""
  segments = turn.get("tts_segments") or []
  reply_segments = [s for s in segments if not s.get("is_filler")]
  learn_prefix = (learn_language or "").lower().split("-")[0]
  texts = [str(s.get("text") or "") for s in reply_segments]
  checks = {
      "tts_segments_emitted": bool(reply_segments),
      "tts_has_target_locale_segment": any(
          str(s.get("language_code") or "").lower().split("-")[0]
          == learn_prefix
          for s in reply_segments
      ),
      "tts_segment_text_clean": (
          bool(reply_segments)
          and not any(_TTS_UNCLEAN_RE.search(t) for t in texts)
      ),
  }
  if capture_tts_audio:
    checks["tts_audio_captured"] = bool(turn.get("tts_audio_captured"))
    checks["tts_all_segments_have_audio"] = bool(reply_segments) and all(
        s.get("audio_wav_base64") for s in reply_segments
    )
  return checks


def xr_language_teacher_metrics(
    preds: Iterator[list[dict[str, Any] | None]],
    gts: Iterator[dict[str, Any]],
    rows: Iterator[Any],
    task_args: custom_tasks.TaskArgs | None = None,
) -> dict[str, float]:
  """Aggregates format, object, translation, and follow-up metrics."""
  del rows, task_args
  n_rows = 0
  turn1_ok: list[bool] = []
  strict: list[bool] = []
  lenient: list[bool] = []
  per_check: dict[str, list[bool]] = {}
  follow_up_requests: list[bool] = []
  follow_up_gating: list[bool] = []
  follow_up_format: list[bool] = []
  follow_up_gating_by_kind: dict[str, list[bool]] = {}
  follow_up_focal: list[bool] = []
  follow_up_new_word_card: list[bool] = []
  elapsed_ms: list[float] = []
  completion_tokens: list[float] = []
  # Per-component latency (see _LATENCY_FIELDS) and process memory (see
  # _MEMORY_FIELDS), device-side, split by turn 1 vs follow-ups. Missing /
  # non-positive values (e.g. ASR fields on a Core Chat turn) are skipped.
  latency: dict[str, dict[str, list[float]]] = {
      key: {"turn1": [], "follow_up": []} for key in _LATENCY_FIELDS
  }
  memory: dict[str, dict[str, list[float]]] = {
      key: {"turn1": [], "follow_up": []} for key in _MEMORY_FIELDS
  }
  lesson_handler_ms: list[float] = []  # Sum over all turns of a row.
  # E2E ASR (turn 1 only): transcript vs. the manifest question.
  asr_non_empty: list[bool] = []
  asr_exact: list[bool] = []
  asr_wer: list[float] = []
  asr_cer: list[float] = []
  # E2E TTS (turn 1 only).
  tts_checks: dict[str, list[bool]] = {}
  tts_audio_ms: list[float] = []
  tts_filler_spoken: list[bool] = []
  tts_filler_presynthesized: list[bool] = []
  pass2_decisions: dict[str, dict[str, list[bool]]] = {
      "turn1": {},
      "follow_up": {},
  }

  def _collect_device_stats(turn: dict[str, Any], scope: str) -> None:
    for key in _LATENCY_FIELDS:
      latency[key][scope].append(float(turn.get(key) or 0.0))
    for key in _MEMORY_FIELDS:
      memory[key][scope].append(float(turn.get(key) or 0.0))
    decision = str(turn.get("pass2_decision") or "").strip().upper()
    if decision:
      for candidate in ("EXTRACT", "SKIP", "REUSE_SESSION_CARD"):
        pass2_decisions[scope].setdefault(candidate.lower(), []).append(
            decision == candidate
        )

  # Turn-1 slices: by question kind (identify / deictic / situational, or
  # "unspecified" for datasets without a turn-1 bank) and by image index.
  turn1_by_slice: dict[str, dict[str, list[bool]]] = {}
  turn1_gating: list[bool] = []
  turn1_gating_by_kind: dict[str, list[bool]] = {}
  turn1_gating_by_exp: dict[str, list[bool]] = {}
  turn1_deictic_in_example: list[bool] = []
  turn1_teaches_target: list[bool] = []
  follow_up_dedup_respected: list[bool] = []

  def _slice(name: str, key: str, ok: bool) -> None:
    turn1_by_slice.setdefault(name, {}).setdefault(key, []).append(ok)

  for responses, gt in zip(preds, gts):
    n_rows += 1
    main_lang = str(gt.get("main_language") or "en-US")
    learn_lang = str(gt.get("learn_language") or "es-ES")
    kind = str(gt.get("turn1_kind") or "unspecified")
    card_exp = str(
        gt.get("turn1_card_expectation")
        or (
            "optional"
            if kind == "deictic"
            else ("object" if gt.get("turn1_expect_card", True) else "none")
        )
    )
    slices = [f"kind_{kind}", f"exp_{card_exp}"]
    if gt.get("image_index") is not None:
      slices.append(f"img{int(gt['image_index'])}")
    turn1 = _parse_turn(responses[0] if responses else None)
    turn1_ok.append(turn1 is not None)
    for s in slices:
      _slice(s, "request_success", turn1 is not None)
    if turn1 is None:
      strict.append(False)
      lenient.append(False)
      turn1_gating.append(False)
      turn1_gating_by_kind.setdefault(kind, []).append(False)
      turn1_gating_by_exp.setdefault(card_exp, []).append(False)
      for s in slices:
        _slice(s, "format_strict", False)
        _slice(s, "format_lenient", False)
        _slice(s, "card_gating_acc", False)
      if gt.get("enable_asr"):
        asr_non_empty.append(False)
        asr_exact.append(False)
        asr_wer.append(1.0)
        asr_cer.append(1.0)
      continue

    # E2E ASR: the device transcribed the spoken question; score it against
    # the typed question that was synthesized.
    if gt.get("enable_asr") or turn1.get("asr_transcript") is not None:
      transcript = str(turn1.get("asr_transcript") or "")
      asr_non_empty.append(bool(transcript.strip()))
      reference = str(gt.get("question") or "")
      wer, cer = asr_error_rates(
          reference, transcript, str(gt.get("main_language") or "")
      )
      asr_exact.append(_asr_norm(reference) == _asr_norm(transcript))
      asr_wer.append(wer)
      asr_cer.append(cer)
    # E2E TTS: segmentation / capture sanity (quality is judged offline).
    if turn1.get("tts_enabled"):
      for name, ok in _tts_checks(
          turn1,
          gt.get("learn_language", ""),
          capture_tts_audio=bool(gt.get("capture_tts_audio", True)),
      ).items():
        tts_checks.setdefault(name, []).append(ok)
      tts_audio_ms.append(float(turn1.get("tts_audio_duration_ms") or 0.0))
      tts_filler_spoken.append(bool(turn1.get("tts_filler_spoken")))
      tts_filler_presynthesized.append(
          bool(turn1.get("tts_filler_presynthesized"))
      )

    effective_expect_card = (
        bool(turn1.get("card_added"))
        if card_exp == "optional"
        else (card_exp != "none")
    )
    checks, style = _format_checks(
        turn1,
        card_expectation=card_exp,
        main_language=main_lang,
        learn_language=learn_lang,
    )
    for name, ok in {**checks, **style}.items():
      per_check.setdefault(f"turn1_{name}", []).append(ok)
    row_strict = all(checks.values())
    card = turn1.get("card") or {}
    if effective_expect_card:
      row_lenient = (
          checks["reply_nonblank"]
          and checks.get("card_present", False)
          and bool(card.get("word"))
      )
    else:
      row_lenient = checks["reply_nonblank"] and checks.get(
          "no_card_added", False
      )
    strict.append(row_strict)
    lenient.append(row_lenient)
    if card_exp == "optional":
      gating_ok = True
    else:
      gating_ok = bool(turn1.get("card_added")) == (card_exp != "none")
    turn1_gating.append(gating_ok)
    turn1_gating_by_kind.setdefault(kind, []).append(gating_ok)
    turn1_gating_by_exp.setdefault(card_exp, []).append(gating_ok)
    if kind == "deictic":
      # Check the card example when present, else the <target> spans in reply.
      deictic_text = card.get("example") or " ".join(
          _target_spans(_pass1_reply_body(turn1))
      )
      turn1_deictic_in_example.append(
          _has_bare_demonstrative(deictic_text, gt["learn_language"])
      )
    turn1_teaches_target.append(checks.get("has_target_span", False))
    for s in slices:
      _slice(s, "format_strict", row_strict)
      _slice(s, "format_lenient", row_lenient)
      _slice(s, "card_gating_acc", gating_ok)

    elapsed_ms.append(float(turn1.get("elapsed_ms") or 0.0))
    completion_tokens.append(float(turn1.get("completion_tokens") or 0.0))
    _collect_device_stats(turn1, "turn1")
    lesson_total = float(turn1.get("handler_elapsed_ms") or 0.0)

    for i, follow_up in enumerate(gt.get("follow_ups", []), start=1):
      resp = responses[i] if i < len(responses) else None
      turn = _parse_turn(resp)
      follow_up_requests.append(turn is not None)
      fu_exp = str(
          follow_up.get("card_expectation")
          or ("object" if follow_up.get("expect_card") else "none")
      )
      fu_kind = follow_up.get("kind") or (
          "card" if fu_exp != "none" else "no_card"
      )
      by_kind = follow_up_gating_by_kind.setdefault(fu_kind, [])
      if turn is None:
        follow_up_gating.append(False)
        by_kind.append(False)
        follow_up_format.append(False)
        if fu_kind == "repeat":
          follow_up_dedup_respected.append(False)
        if follow_up.get("must_mention_focal"):
          follow_up_focal.append(False)
        if follow_up.get("expect_word_label"):
          follow_up_new_word_card.append(False)
        continue
      if fu_exp == "optional":
        gating_ok = True
      else:
        gating_ok = bool(turn.get("card_added")) == (fu_exp != "none")
      follow_up_gating.append(gating_ok)
      by_kind.append(gating_ok)
      if fu_kind == "repeat":
        follow_up_dedup_respected.append(not bool(turn.get("card_added")))
      _collect_device_stats(turn, "follow_up")
      lesson_total += float(turn.get("handler_elapsed_ms") or 0.0)
      fchecks, fstyle = _format_checks(
          turn,
          card_expectation=fu_exp,
          main_language=main_lang,
          learn_language=learn_lang,
      )
      for name, ok in {**fchecks, **fstyle}.items():
        per_check.setdefault(f"follow_up_{name}", []).append(ok)
      follow_up_format.append(all(fchecks.values()))
      if follow_up.get("must_mention_focal"):
        follow_up_focal.append(_focal_consistency(turn, turn1, gt))
      if follow_up.get("expect_word_label"):
        # Correctness of the new card is judged offline; here track that a
        # complete 4-field card was produced.
        follow_up_new_word_card.append(fstyle.get("card_complete", False))
    lesson_handler_ms.append(lesson_total)

  if n_rows == 0:
    return {"num_rows": 0.0}

  metrics: dict[str, float] = {
      "num_rows": float(n_rows),
      "turn1_request_success": _rate(turn1_ok),
      "format_strict": _rate(strict),
      "format_lenient": _rate(lenient),
      "num_follow_ups": float(len(follow_up_requests)),
      "follow_up_request_success": _rate(follow_up_requests),
      "follow_up_card_gating_acc": _rate(follow_up_gating),
      "follow_up_format_strict": _rate(follow_up_format),
      "follow_up_focal_consistency": _rate(follow_up_focal),
      "follow_up_new_word_card_complete": _rate(follow_up_new_word_card),
      "turn1_mean_elapsed_ms": (
          statistics.fmean(elapsed_ms) if elapsed_ms else 0.0
      ),
      "turn1_mean_completion_tokens": (
          statistics.fmean(completion_tokens) if completion_tokens else 0.0
      ),
  }
  if asr_non_empty:
    metrics["turn1_asr_n"] = float(len(asr_non_empty))
    metrics["turn1_asr_non_empty_rate"] = _rate(asr_non_empty)
    metrics["turn1_asr_exact_match"] = _rate(asr_exact)
    metrics["turn1_asr_wer"] = statistics.fmean(asr_wer)
    metrics["turn1_asr_cer"] = statistics.fmean(asr_cer)
  if tts_checks:
    metrics["turn1_tts_n"] = float(len(next(iter(tts_checks.values()))))
    for name, flags in sorted(tts_checks.items()):
      metrics[f"turn1_{name}_rate"] = _rate(flags)
    if tts_filler_spoken:
      metrics["turn1_tts_filler_spoken_rate"] = _rate(tts_filler_spoken)
    if tts_filler_presynthesized:
      metrics["turn1_tts_filler_presynthesized_rate"] = _rate(
          tts_filler_presynthesized
      )
  for scope, by_decision in pass2_decisions.items():
    for dec_name, flags in sorted(by_decision.items()):
      if flags:
        metrics[f"{scope}_pass2_decision_{dec_name}_rate"] = _rate(flags)
  for kind, flags in sorted(follow_up_gating_by_kind.items()):
    metrics[f"follow_up_gating_acc_{kind}"] = _rate(flags)
  for name, flags in sorted(per_check.items()):
    metrics[name] = _rate(flags)
  metrics["turn1_card_gating_acc"] = _rate(turn1_gating)
  for kind, flags in sorted(turn1_gating_by_kind.items()):
    metrics[f"turn1_card_gating_acc_{kind}"] = _rate(flags)
  for exp, flags in sorted(turn1_gating_by_exp.items()):
    metrics[f"turn1_card_gating_acc_exp_{exp}"] = _rate(flags)
  if follow_up_dedup_respected:
    metrics["follow_up_dedup_respected"] = _rate(follow_up_dedup_respected)
  if turn1_deictic_in_example:
    metrics["turn1_deictic_in_example"] = _rate(turn1_deictic_in_example)
    metrics["turn1_deictic_n"] = float(len(turn1_deictic_in_example))
  if turn1_teaches_target:
    metrics["turn1_teaches_target"] = _rate(turn1_teaches_target)
  for slice_name, by_key in sorted(turn1_by_slice.items()):
    if slice_name == "kind_unspecified":
      continue  # Unspecified kind: no kind slice to report.
    for key, flags in sorted(by_key.items()):
      metrics[f"turn1_{slice_name}_{key}"] = _rate(flags)
    metrics[f"turn1_{slice_name}_n"] = float(
        len(by_key.get("request_success", []))
    )

  def _stats(prefix: str, values: list[float]) -> None:
    vals = [v for v in values if v > 0.0]
    if not vals:
      return
    q = statistics.quantiles(vals, n=10) if len(vals) >= 2 else [vals[0]] * 9
    metrics[f"{prefix}_mean"] = statistics.fmean(vals)
    metrics[f"{prefix}_p50"] = statistics.median(vals)
    metrics[f"{prefix}_p90"] = q[8]

  # Device-side per-component latency. The first row on each device also pays
  # model load (visible in setup_elapsed_ms); p50 is unaffected by it.
  for key, sinks in latency.items():
    name = _LATENCY_FIELDS[key]
    _stats(f"turn1_{name}", sinks["turn1"])
    _stats(f"follow_up_{name}", sinks["follow_up"])
  _stats("lesson_handler_elapsed_ms", lesson_handler_ms)
  _stats("turn1_tts_audio_duration_ms", tts_audio_ms)
  # Process memory (MB) at each stage of the turn plus turn peak / average.
  all_peaks: list[float] = []
  all_native: list[float] = []
  for key, sinks in memory.items():
    _stats(f"turn1_{key}", sinks["turn1"])
    _stats(f"follow_up_{key}", sinks["follow_up"])
    if key == "mem_peak_turn_pss_mb":
      all_peaks = sinks["turn1"] + sinks["follow_up"]
    elif key == "native_heap_allocated_mb":
      all_native = sinks["turn1"] + sinks["follow_up"]
  if any(v > 0.0 for v in all_peaks):
    metrics["max_peak_turn_pss_mb"] = max(all_peaks)
  if any(v > 0.0 for v in all_native):
    metrics["max_native_heap_allocated_mb"] = max(all_native)
  return metrics


def xr_language_teacher_sample_input(
    row: custom_tasks.DatasetRow,
) -> list[dict[str, Any]]:
  """Strips bulky question audio while keeping image_base64 for offline judges."""
  return [
      {k: v for k, v in req.items() if k != "question_audio_base64"}
      for req in row.get("requests", [])
  ]


xr_language_teacher_task = custom_tasks.CustomTask(
    name="xr_language_teacher",
    endpoint="v1/xr_language_teacher",
    dataset=xr_language_teacher_dataset,
    metric_fn=xr_language_teacher_metrics,
    sample_input_fn=xr_language_teacher_sample_input,
)

custom_tasks.TaskRegistry.global_registry().register(xr_language_teacher_task)
