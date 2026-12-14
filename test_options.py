import unittest
from contextlib import redirect_stderr
from io import StringIO

from experiment_options import parse_options


class OptionsTests(unittest.TestCase):
    def test_short_run(self):
        args = parse_options(97, 20000, .3, 1., ["--no-show", "--steps", "2"])
        self.assertEqual((args.steps, args.show, args.seed), (2, False, 42))

    def test_invalid_settings(self):
        for option in ["--steps 0", "--fraction 1", "--fraction 0", "--decay nan"]:
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_options(97, 20000, .3, 1., option.split())
