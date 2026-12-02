import ctypes as c
import sys
import unittest

from bsm.autoswitch import INPUT, KEY_SCANCODES, KEY_VK, AutoSprint, AutoSwitcher


class AutoSwitchTests(unittest.TestCase):
    def test_input_struct_size_on_windows(self):
        if sys.platform == "win32":
            expected = 40 if c.sizeof(c.c_void_p) == 8 else 28
            self.assertEqual(c.sizeof(INPUT), expected)

    def test_cycles_keys_on_interval_and_respects_guards(self):
        sent = []
        keys_down = set()
        switcher = AutoSwitcher(
            keys=["1", "2", "3"],
            interval=2.8,
            sender=lambda k: sent.append(k) or True,
            key_reader=lambda vk: vk in keys_down,
        )

        # Inactive, out-of-game, unlocated, or unmounted does nothing.
        self.assertEqual(switcher.step(1.0, active=False, game_foreground=True, located=True, mounted=True), (False, False))
        self.assertEqual(switcher.step(2.0, active=True, game_foreground=False, located=True, mounted=True), (False, False))
        self.assertEqual(switcher.step(3.0, active=True, game_foreground=True, located=False, mounted=True), (False, False))
        self.assertEqual(switcher.step(4.0, active=True, game_foreground=True, located=True, mounted=False), (False, False))
        self.assertEqual(sent, [])

        # Arms while mounted, then dismounting resets timer.
        self.assertEqual(switcher.step(5.0, active=True, game_foreground=True, located=True, mounted=True), (False, False))
        self.assertEqual(switcher.step(6.0, active=True, game_foreground=True, located=True, mounted=False), (False, False))
        self.assertEqual(switcher.next_press, 0.0)

        # First eligible tick arms timer at now + 2.8s.
        self.assertEqual(switcher.step(10.0, active=True, game_foreground=True, located=True), (False, False))
        self.assertEqual(switcher.step(12.7, active=True, game_foreground=True, located=True), (False, False))

        # Fires '1', then '2', then '3', then '1'.
        self.assertEqual(switcher.step(12.8, active=True, game_foreground=True, located=True), (True, False))
        self.assertEqual(switcher.step(15.6, active=True, game_foreground=True, located=True), (True, False))
        self.assertEqual(switcher.step(18.4, active=True, game_foreground=True, located=True), (True, False))
        self.assertEqual(switcher.step(21.2, active=True, game_foreground=True, located=True), (True, False))
        self.assertEqual(sent, ["1", "2", "3", "1"])

        # Modifier key held blocks sending.
        keys_down.add(0x11)  # Ctrl
        self.assertEqual(switcher.step(24.0, active=True, game_foreground=True, located=True), (False, False))
        keys_down.clear()

        # Pause suppresses sending until expiry.
        switcher.pause_for(3.0, now=24.0)
        self.assertEqual(switcher.step(26.9, active=True, game_foreground=True, located=True), (False, False))
        self.assertEqual(switcher.step(27.0, active=True, game_foreground=True, located=True), (True, False))

    def test_manual_key_edge_triggers_scan_and_resets_auto_timer(self):
        sent = []
        keys_down = set()
        switcher = AutoSwitcher(
            keys=["1", "2", "3"],
            interval=2.8,
            sender=lambda k: sent.append(k) or True,
            key_reader=lambda vk: vk in keys_down,
        )
        switcher.step(10.0, active=True, game_foreground=True, located=True)  # next_press = 12.8

        # Player presses '2' manually at t=11.5s.
        keys_down.add(KEY_VK["2"])
        self.assertEqual(switcher.step(11.5, active=True, game_foreground=True, located=True), (False, True))
        # Holding '2' on next tick does not re-trigger.
        self.assertEqual(switcher.step(11.6, active=True, game_foreground=True, located=True), (False, False))
        keys_down.clear()

        # Auto timer was pushed out to 11.5 + 2.8 = 14.3s.
        self.assertEqual(switcher.step(12.9, active=True, game_foreground=True, located=True), (False, False))
        self.assertEqual(switcher.step(14.3, active=True, game_foreground=True, located=True), (True, False))
        self.assertEqual(sent, ["1"])

    def test_auto_sprint_fires_only_when_mounted_and_dash_ready(self):
        self.assertEqual(KEY_SCANCODES["shift"], 0x2A)
        self.assertNotIn("shift", KEY_VK)

        sprints = []
        keys_down = set()
        sprint = AutoSprint(
            min_interval=1.2,
            sender=lambda: sprints.append("shift") or True,
            key_reader=lambda vk: vk in keys_down,
        )

        # Guards: inactive, unmounted, or dash on cooldown never fire.
        self.assertFalse(sprint.step(1.0, active=False, game_foreground=True, located=True, mounted=True, dash_ready=True))
        self.assertFalse(sprint.step(1.2, active=True, game_foreground=True, located=True, mounted=False, dash_ready=True))
        self.assertFalse(sprint.step(1.4, active=True, game_foreground=True, located=True, mounted=True, dash_ready=False))
        self.assertEqual(sprints, [])

        # Modifier key held blocks sending.
        keys_down.add(0x10)
        self.assertFalse(sprint.step(2.0, active=True, game_foreground=True, located=True, mounted=True, dash_ready=True))
        keys_down.clear()

        # Fires immediately once ready and respects min_interval.
        self.assertTrue(sprint.step(2.2, active=True, game_foreground=True, located=True, mounted=True, dash_ready=True))
        self.assertFalse(sprint.step(2.8, active=True, game_foreground=True, located=True, mounted=True, dash_ready=True))
        self.assertTrue(sprint.step(3.5, active=True, game_foreground=True, located=True, mounted=True, dash_ready=True))
        self.assertEqual(sprints, ["shift", "shift"])


if __name__ == "__main__":
    unittest.main()
