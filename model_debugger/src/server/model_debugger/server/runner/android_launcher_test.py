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

"""Tests of the Android launcher, with adb stubbed."""

import hashlib
import pathlib
import shutil
import socket
import time
from unittest import mock

from absl.testing import absltest
from model_debugger.server.runner import android_launcher
from model_debugger.server.runner import app_version
from model_debugger.server.runner import launch_records
from model_debugger.server.runner import launcher
from model_debugger.server.runner import launchers
from model_debugger.server.runner import runner_builds
from model_debugger.server.runner import tool
from model_debugger.server.testing import fake_runner
from model_debugger.server.testing import fake_tools
from model_debugger.server.testing import test_main
from model_debugger.server.util import json_file

_APP = launcher.APP_ID
# This computer has no runner build: only the tools give devices.
_NO_BUILDS = runner_builds.RunnerBuilds(None, None)
_ADB = fake_tools.ADB


def _android(
    test: absltest.TestCase, outputs: dict[tuple[str, ...], str]
) -> fake_tools.FakeTools:
  tools = fake_tools.FakeTools(outputs)
  test.enter_context(mock.patch.object(tool, 'run', tools))
  test.enter_context(
      mock.patch.object(android_launcher, 'find_adb', lambda: _ADB)
  )
  test.enter_context(mock.patch.object(shutil, 'which', lambda _tool: None))
  return tools


def _android_outputs(port: int) -> dict[tuple[str, ...], str]:
  return fake_tools.android_outputs(port)


# The APK the server is given, and the App it installs: this server's version.
_APK = pathlib.Path('/apps/runner.apk')
_CURRENT_APP = (
    f'Packages:\n  Package [{_APP}] (5a3c9e1):\n    versionName='
    f'{app_version.LITERT_LM_COMMIT} (2026-11-11)\n'
)


def _installs(
    outputs: dict[tuple[str, ...], str], serial: str
) -> dict[tuple[str, ...], str]:
  """`outputs`, with adb installing _APK on `serial`, which then shows it."""
  adb = (_ADB, '-s', serial)
  dumpsys = (*adb, 'shell', 'dumpsys', 'package', _APP)
  install = (*adb, 'install', '--no-streaming', '-r', '-d', str(_APK))

  class Outputs(dict):

    def get(self, command, default=None):
      if command == install:
        self[dumpsys] = _CURRENT_APP
        return 'Success\n'
      return super().get(command, default)

  return Outputs(outputs)


class AndroidLauncherTest(absltest.TestCase):
  """Tests of the Android launcher, with adb stubbed."""

  def test_android_devices_are_the_authorized_ones_with_their_app(self):
    """Each authorized device is listed, with its App's version or none."""
    tools = _android(self, _android_outputs(1))
    self.assertEqual(
        launchers.Launchers(_NO_BUILDS).devices(),
        [
            launcher.Device(
                'android:R5CW',
                'SM-S928B',
                'Android',
                'adb',
                False,
                app=app_version.App(
                    True,
                    '61dcfc77225019e067580dceb3ea268483d1938c',
                    '2026-10-15',
                ),
            ),
            launcher.Device(
                'android:emulator-5554',
                'sdk_gphone64',
                'Android',
                'adb',
                False,
                app=app_version.App(installed=False),
            ),
        ],
    )
    # ZY22 is not authorized: adb asks it nothing.
    self.assertFalse(any('ZY22' in command for command in tools.commands))
    # Read without starting the App.
    self.assertFalse(any('am' in command for command in tools.commands))

  def test_a_device_without_the_app_launches_none(self):
    """A launch on a device without the App refuses, starting nothing."""
    tools = _android(self, _android_outputs(1))
    found = launchers.Launchers(_NO_BUILDS)
    tools.commands.clear()
    with self.assertRaisesRegex(RuntimeError, 'No Runner App'):
      found.launch('android:emulator-5554')
    self.assertFalse(any('am' in command for command in tools.commands))

  def test_given_the_apk_a_device_without_the_app_installs_it(self):
    """Given the APK, a device without the App is listed as installing it."""
    _android(self, _android_outputs(1))
    devices = launchers.Launchers(_NO_BUILDS, _APK).devices()
    by_id = {device.id: device for device in devices}
    self.assertTrue(by_id['android:emulator-5554'].installs_app)
    self.assertFalse(by_id['android:emulator-5554'].without_app)
    # R5CW's App is of another version than this server's: replaced too.
    self.assertTrue(by_id['android:R5CW'].installs_app)

  def test_without_the_apk_a_device_without_the_app_is_without_app(self):
    """Without the APK, a device without the App installs none."""
    _android(self, _android_outputs(1))
    devices = launchers.Launchers(_NO_BUILDS).devices()
    by_id = {device.id: device for device in devices}
    self.assertFalse(by_id['android:emulator-5554'].installs_app)
    self.assertTrue(by_id['android:emulator-5554'].without_app)

  def test_a_device_without_the_app_gets_it_before_the_launch(self):
    """Given the APK, a launch installs it where no App is installed."""
    with fake_runner.FakeRunner(fake_runner.no_reply) as runner:
      port = int(runner.address.rsplit(':', 1)[1])
      outputs = _android_outputs(port)
      # R5CW, which the fake adb launches on, without the App.
      outputs[(_ADB, '-s', 'R5CW', 'shell', 'dumpsys', 'package', _APP)] = ''
      tools = _android(self, _installs(outputs, 'R5CW'))
      found = launchers.Launchers(_NO_BUILDS, _APK)
      tools.commands.clear()
      launched = found.launch('android:R5CW')
      adb = (_ADB, '-s', 'R5CW')
      self.assertIn(
          (*adb, 'install', '--no-streaming', '-r', '-d', str(_APK)),
          tools.commands,
      )
      self.assertFalse(launched.device.without_app)
      self.assertFalse(launched.device.installs_app)
      launched.stop()

  def test_an_app_of_another_version_is_replaced_before_the_launch(self):
    """Given the APK, a launch installs it over an App of another version."""
    with fake_runner.FakeRunner(fake_runner.no_reply) as runner:
      port = int(runner.address.rsplit(':', 1)[1])
      tools = _android(self, _installs(_android_outputs(port), 'R5CW'))
      found = launchers.Launchers(_NO_BUILDS, _APK)
      tools.commands.clear()
      launched = found.launch('android:R5CW')
      adb = (_ADB, '-s', 'R5CW')
      install = tools.commands.index(
          (*adb, 'install', '--no-streaming', '-r', '-d', str(_APK))
      )
      start = tools.commands.index(
          (*adb, 'shell', 'am', 'start', '-W', '-n', f'{_APP}/.RunnerActivity')
      )
      self.assertLess(install, start)
      self.assertEqual(launched.address, runner.address)
      launched.stop()

  def test_the_app_this_server_is_written_for_is_left_installed(self):
    """An App of this server's version is launched as it is."""
    with fake_runner.FakeRunner(fake_runner.no_reply) as runner:
      port = int(runner.address.rsplit(':', 1)[1])
      outputs = _android_outputs(port)
      outputs[(_ADB, '-s', 'R5CW', 'shell', 'dumpsys', 'package', _APP)] = (
          _CURRENT_APP
      )
      tools = _android(self, outputs)
      launched = launchers.Launchers(_NO_BUILDS, _APK).launch('android:R5CW')
      self.assertFalse(any('install' in command for command in tools.commands))
      launched.stop()

  def test_an_install_that_fails_launches_nothing(self):
    """A failed install fails the launch, starting nothing."""
    tools = _android(self, _android_outputs(1))
    found = launchers.Launchers(_NO_BUILDS, _APK)
    tools.commands.clear()
    with self.assertRaisesRegex(RuntimeError, 'install'):
      found.launch('android:emulator-5554')
    self.assertFalse(any('am' in command for command in tools.commands))

  def test_android_launch_starts_the_app_afresh_and_forwards(self):
    """An Android launch restarts the App and forwards a free port."""
    with fake_runner.FakeRunner(fake_runner.no_reply) as runner:
      port = int(runner.address.rsplit(':', 1)[1])
      tools = _android(self, _android_outputs(port))
      found = launchers.Launchers(_NO_BUILDS)
      tools.commands.clear()
      launched = found.launch('android:R5CW')
      self.assertEqual(launched.address, runner.address)
      adb = (_ADB, '-s', 'R5CW')
      launch_commands = [cmd for cmd in tools.commands if cmd[:3] == adb][-4:]
      self.assertEqual(
          launch_commands,
          [
              (*adb, 'shell', 'am', 'force-stop', _APP),
              (
                  *adb,
                  'shell',
                  'am',
                  'start',
                  '-W',
                  '-n',
                  f'{_APP}/.RunnerActivity',
              ),
              (*adb, 'shell', 'pidof', _APP),
              (*adb, 'forward', 'tcp:0', 'tcp:8769'),
          ],
      )
      self.assertTrue(launched.alive())

      tools.commands.clear()
      launched.stop()
      launched.stop()
      self.assertEqual(
          tools.commands,
          [
              (*adb, 'shell', 'am', 'force-stop', _APP),
              (*adb, 'forward', '--remove', f'tcp:{port}'),
          ],
      )
      self.assertFalse(launched.alive())

  def test_android_launch_without_an_answer_cleans_up(self):
    """An Android launch nobody answers stops the App and the forward."""
    self.enter_context(mock.patch.object(launcher, 'LAUNCH_SECONDS', 1))
    with socket.socket() as unused:
      unused.bind(('127.0.0.1', 0))
      port = unused.getsockname()[1]
    tools = _android(self, _android_outputs(port))
    with self.assertRaisesRegex(RuntimeError, 'No runner answered'):
      launchers.Launchers(_NO_BUILDS).launch('android:R5CW')
    self.assertEqual(
        tools.commands[-2:],
        [
            (_ADB, '-s', 'R5CW', 'shell', 'am', 'force-stop', _APP),
            (_ADB, '-s', 'R5CW', 'forward', '--remove', f'tcp:{port}'),
        ],
    )

  def test_an_app_gone_while_starting_says_what_to_check(self):
    """A start whose App is not running says what to check on the phone."""
    _android(self, {})  # pidof finds no App.
    device = launcher.Device('android:R5CW', 'Pixel 8', 'Android', 'adb', False)
    launched = android_launcher._AndroidRunner(
        device,
        [_ADB, '-s', 'R5CW'],
        1,
        launch_records.LaunchRecords().add({}, lambda: None),
    )
    with self.assertRaises(RuntimeError) as raised:
      launched.wait_until_serving(time.monotonic() + 5)
    self.assertEqual(
        str(raised.exception),
        'No Runner App is running on Pixel 8: check it is installed and '
        'the screen is unlocked.',
    )

  def test_a_launch_is_recorded_until_stopped(self):
    """The record names the serial, the App's pid and the forward."""
    records = pathlib.Path(self.create_tempdir().full_path)
    with fake_runner.FakeRunner(fake_runner.no_reply) as runner:
      port = int(runner.address.rsplit(':', 1)[1])
      _android(self, _android_outputs(port))
      found = launchers.Launchers(_NO_BUILDS)
      found.record_in(records)
      launched = found.launch('android:R5CW')
      (path,) = records.glob('*.json')
      self.assertEqual(
          json_file.read_json(path),
          {
              'kind': 'android',
              'serial': 'R5CW',
              'pid': fake_tools.APP_PID,
              'port': port,
          },
      )
      launched.stop()
      self.assertEqual(list(records.iterdir()), [])

  def test_stop_all_stops_the_app_and_removes_the_forward(self):
    """As the server exits, a runner still running is stopped."""
    with fake_runner.FakeRunner(fake_runner.no_reply) as runner:
      port = int(runner.address.rsplit(':', 1)[1])
      tools = _android(self, _android_outputs(port))
      found = launchers.Launchers(_NO_BUILDS)
      launched = found.launch('android:R5CW')
      tools.commands.clear()
      found.stop_all()
      adb = (_ADB, '-s', 'R5CW')
      self.assertEqual(
          tools.commands,
          [
              (*adb, 'shell', 'am', 'force-stop', _APP),
              (*adb, 'forward', '--remove', f'tcp:{port}'),
          ],
      )
      self.assertFalse(launched.alive())
      with self.assertRaisesRegex(RuntimeError, 'stopping'):
        found.launch('android:R5CW')

  def test_a_leftover_forward_and_app_are_stopped(self):
    """What a killed server recorded goes, once adb shows it is still so."""
    records = pathlib.Path(self.create_tempdir().full_path)
    recorded = launch_records.LaunchRecords()
    recorded.keep_in(records)
    recorded.add(
        {
            'kind': 'android',
            'serial': 'R5CW',
            'pid': fake_tools.APP_PID,
            'port': 5000,
        },
        lambda: None,
    )
    tools = _android(self, _android_outputs(5000))
    found = launchers.Launchers(_NO_BUILDS)
    tools.commands.clear()
    found.record_in(records)
    adb = (_ADB, '-s', 'R5CW')
    self.assertEqual(
        tools.commands,
        [
            (_ADB, 'forward', '--list'),
            (*adb, 'forward', '--remove', 'tcp:5000'),
            (*adb, 'shell', 'pidof', _APP),
            (*adb, 'shell', 'am', 'force-stop', _APP),
        ],
    )
    self.assertEqual(list(records.iterdir()), [])

  def test_a_leftover_no_longer_there_is_left_alone(self):
    """Another forward, or a new App process, is not the one recorded."""
    records = pathlib.Path(self.create_tempdir().full_path)
    recorded = launch_records.LaunchRecords()
    recorded.keep_in(records)
    recorded.add(
        {'kind': 'android', 'serial': 'R5CW', 'pid': '99', 'port': 5000},
        lambda: None,
    )
    # adb forwards another port to the App, and the App is pid 4242.
    tools = _android(self, _android_outputs(6000))
    found = launchers.Launchers(_NO_BUILDS)
    tools.commands.clear()
    found.record_in(records)
    self.assertEqual(
        tools.commands,
        [
            (_ADB, 'forward', '--list'),
            (_ADB, '-s', 'R5CW', 'shell', 'pidof', _APP),
        ],
    )

  def test_android_chooses_apk_manifest_and_skips_reinstall_same_sha(self):
    """AndroidLauncher exposes target=android manifests and caches SHA."""
    tmp = pathlib.Path(self.create_tempdir().full_path)
    manifests = tmp / 'runners.d'
    apk_a = tmp / 'apk_a' / 'runner.apk'
    apk_b = tmp / 'apk_b' / 'runner.apk'
    for apk, data in ((apk_a, b'apk-a'), (apk_b, b'apk-b')):
      apk.parent.mkdir(parents=True)
      apk.write_bytes(data)
      runner_builds.write_manifest(
          manifests,
          {
              'id': apk.parent.name,
              'target': 'android',
              'runtime': 'LiteRT-LM',
              'label': f'APK {apk.parent.name}',
              'apk_path': str(apk),
              'sha256': {'runner.apk': hashlib.sha256(data).hexdigest()},
          },
      )
    builds = runner_builds.RunnerBuilds(None, None, manifests=manifests)
    adb = (_ADB, '-s', 'R5CW')
    with fake_runner.FakeRunner(fake_runner.no_reply) as runner:
      outputs = _android_outputs(int(runner.address.rsplit(':', 1)[1]))
      outputs[(*adb, 'install', '--no-streaming', '-r', '-d', str(apk_a))] = (
          'Success\n'
      )
      outputs[(*adb, 'install', '--no-streaming', '-r', '-d', str(apk_b))] = (
          'Success\n'
      )
      tools = _android(self, outputs)
      found = launchers.Launchers(builds)
      devices = {d.id: d for d in found.devices()}
      self.assertTrue(devices['android:R5CW'].chooses_build)
      self.assertFalse(devices['android:emulator-5554'].without_app)
      build_ids = [b.id for b in found.builds('android:R5CW')]
      self.assertEqual(build_ids, ['apk_a', 'apk_b', runner_builds.INSTALLED])

      # First launch installs apk_a.
      launched1 = found.launch('android:R5CW', build='apk_a')
      launched1.stop()
      installs_after_first = [c for c in tools.commands if 'install' in c]
      self.assertEqual(len(installs_after_first), 1)
      self.assertIn(str(apk_a), installs_after_first[0])

      # Second launch of same apk_a skips adb install (same SHA).
      launched2 = found.launch('android:R5CW', build='apk_a')
      launched2.stop()
      installs_after_second = [c for c in tools.commands if 'install' in c]
      self.assertEqual(len(installs_after_second), 1)

      # Switching to apk_b installs apk_b with -r -d.
      launched3 = found.launch('android:R5CW', build='apk_b')
      launched3.stop()
      installs_after_third = [c for c in tools.commands if 'install' in c]
      self.assertEqual(len(installs_after_third), 2)
      self.assertIn(str(apk_b), installs_after_third[1])


if __name__ == '__main__':
  test_main.main()
