import os
import runpy
import unittest


class MainScriptTests(unittest.TestCase):
    def test_main_exits_immediately_on_zero_bet(self):
        script_path = os.path.join(os.path.dirname(__file__), "..", "main.py")

        def fake_input(prompt=""):
            return "0"

        def fake_exit():
            raise SystemExit

        with unittest.mock.patch("builtins.input", fake_input), \
             unittest.mock.patch("builtins.exit", fake_exit), \
             unittest.mock.patch("builtins.print"):
            with self.assertRaises(SystemExit):
                runpy.run_path(script_path, run_name="__main__")
