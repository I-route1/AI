import unittest
from unittest.mock import Mock

import torch
from PIL import Image

from ocr.inference import OCRRecognizer


class BlankCropTest(unittest.TestCase):
    def setUp(self):
        self.recognizer = OCRRecognizer.__new__(OCRRecognizer)
        self.recognizer.trim = True
        self.recognizer.device = torch.device('cpu')
        self.recognizer.idx2char = {1: '가', 2: '나'}
        self.recognizer.model = Mock()

    def test_uniform_and_empty_inputs_do_not_run_the_model(self):
        white = Image.new('L', (120, 40), 255)
        gray = Image.new('L', (120, 40), 137)
        self.assertEqual(self.recognizer.recognize(white), '')
        self.assertEqual(self.recognizer.recognize_batch([white, gray]), ['', ''])
        self.assertEqual(self.recognizer.recognize_batch([]), [])
        self.recognizer.model.assert_not_called()

    def test_mixed_batch_preserves_answer_order_and_keeps_faint_ink(self):
        blank = Image.new('L', (120, 40), 255)
        ink = blank.copy()
        ink.paste(250, (30, 10, 50, 30))
        self.recognizer.model.return_value = torch.tensor([[[0., 10., 0.], [0., 0., 10.]]])
        self.assertEqual(self.recognizer.recognize_batch([blank, ink, blank, ink]), ['', '가', '', '나'])
        self.assertEqual(self.recognizer.model.call_args.args[0].shape[0], 2)
