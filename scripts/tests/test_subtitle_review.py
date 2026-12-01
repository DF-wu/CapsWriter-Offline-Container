"""Regression coverage for subtitle splitting and word-start-only timing."""
from __future__ import annotations

import difflib
import importlib.util
import logging
import re
import sys
import unittest
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts.tests.test_upstream_refresh import load_definitions


class SubtitleReviewTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        constants = SimpleNamespace(**load_definitions("core/constants.py"))
        constant_import = patch.dict(sys.modules, {"core.constants": constants})
        constant_import.start()
        cls.addClassCleanup(constant_import.stop)
        cls.handler = load_definitions(
            "core/client/transcribe/result_handler.py", {"ResultHandler"}, re=re,
        )["ResultHandler"]
        cls.match_words = staticmethod(load_definitions(
            "core/tools/srt_from_txt.py", {"lines_match_words"},
            re=re, difflib=difflib, timedelta=timedelta,
            srt=SimpleNamespace(Subtitle=lambda **kwargs: SimpleNamespace(**kwargs)),
        )["lines_match_words"])

    def test_chinese_comma_splits_without_whitespace(self):
        self.assertEqual(
            self.handler.smart_split("今天我們測試字幕分行，明天繼續測試其他功能。"),
            "今天我們測試字幕分行，\n明天繼續測試其他功能。",
        )

    def test_english_comma_still_requires_whitespace(self):
        for source, expected in (
            ("We have four words,these are four words.",
             ["We have four words,these are four words."]),
            ("We have four words, these are four words.",
             ["We have four words,", "these are four words."]),
        ):
            with self.subTest(source=source):
                self.assertEqual(
                    [line.strip() for line in self.handler.smart_split(source).splitlines()],
                    expected,
                )

    def test_cjk_threshold_ignores_punctuation_and_counts_kana(self):
        for source, expected in (
            ("甲乙丙，丁戊己庚。", "甲乙丙，丁戊己庚。"),
            ("甲乙丙丁，戊己庚。", "甲乙丙丁，戊己庚。"),
            ("甲乙丙丁，戊己庚辛。", "甲乙丙丁，\n戊己庚辛。"),
            ("あいうえ，カキクケ。", "あいうえ，\nカキクケ。"),
            ("ｱｲｳｴ，甲乙丙丁。", "ｱｲｳｴ，\n甲乙丙丁。"),
            ("𠀀𠀁𠀂𠀃，甲乙丙丁。", "𠀀𠀁𠀂𠀃，\n甲乙丙丁。"),
            ("あいう，カキクケ。", "あいう，カキクケ。"),
            ("㐀㐁㐂㐃，甲乙丙丁。", "㐀㐁㐂㐃，\n甲乙丙丁。"),
            ("甲乙ASR，丙丁戊己。", "甲乙ASR，丙丁戊己。"),
        ):
            with self.subTest(source=source):
                self.assertEqual(self.handler.smart_split(source), expected)

    def test_count_units_excludes_punctuation_only_words(self):
        for source, expected in (
            ("，。！？ … —", 0), ("甲乙丙，", 3),
            ("あいうえカキクケ。", 8), ("㐀㐁㐂㐃", 4),
            ("甲乙 ASR test!", 4), ("can't re-enter", 2),
        ):
            with self.subTest(source=source):
                self.assertEqual(self.handler.count_units(source), expected)

    def test_saving_results_only_changes_sibling_txt_when_enabled(self):
        config = SimpleNamespace(file_save_txt=False, file_save_srt=False,
                                 file_save_merge=False, file_save_json=False)
        handler = load_definitions(
            "core/client/transcribe/result_handler.py", {"ResultHandler"},
            re=re, Config=config, logger=logging.getLogger(__name__),
        )["ResultHandler"]
        message = SimpleNamespace(text="Next meeting.", text_accu="", tokens=[], timestamps=[])
        with TemporaryDirectory() as directory:
            audio = Path(directory) / "meeting.wav"
            note = audio.with_suffix(".txt")
            original = "我的會議筆記\r\n".encode("utf-8-sig")
            note.write_bytes(original)
            handler.save_results(audio, message)
            self.assertEqual(note.read_bytes(), original)

            config.file_save_txt = True
            handler.save_results(audio, message)
            self.assertEqual(note.read_text(encoding="utf-8"), message.text)

    def assert_subtitles(self, lines, words, expected):
        subtitles = self.match_words(lines, words)
        self.assertEqual(
            [(subtitle.index, subtitle.content,
              subtitle.start.total_seconds(), subtitle.end.total_seconds())
             for subtitle in subtitles],
            expected,
        )

    def test_dense_line_end_cannot_precede_its_last_token(self):
        self.assert_subtitles(
            ["甲乙", "丙"],
            [{"word": "甲", "start": 0.0}, {"word": "乙", "start": 0.95},
             {"word": "丙", "start": 1.0}],
            [(1, "甲乙", 0.0, 0.95), (2, "丙", 1.0, 1.2)],
        )

    def test_multitoken_line_keeps_gap_or_caps_silence(self):
        for next_start, expected_end in ((1.0, 0.9), (10.0, 1.4)):
            with self.subTest(next_start=next_start):
                self.assert_subtitles(
                    ["甲乙", "丙丁"],
                    [{"word": "甲", "start": 0.0}, {"word": "乙", "start": 0.4},
                     {"word": "丙", "start": next_start},
                     {"word": "丁", "start": next_start + 0.2}],
                    [(1, "甲乙", 0.0, expected_end),
                     (2, "丙丁", next_start, next_start + 0.4)],
                )

    def test_final_line_estimates_only_last_token_tail(self):
        line = "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉"
        self.assert_subtitles(
            [line],
            [{"word": char, "start": index * 0.2} for index, char in enumerate(line)],
            [(1, line, 0.0, 4.0)],
        )

    def test_final_english_token_preserves_word_boundaries(self):
        self.assert_subtitles(
            ["We have four words."],
            [{"word": "We", "start": 0.0}, {"word": "have", "start": 0.3},
             {"word": "four words", "start": 0.6}],
            [(1, "We have four words.", 0.0, 1.3)],
        )

    def test_halfwidth_kana_and_supplementary_han_tail(self):
        for first, last in (("ｱｲ", "ｳｴ"), ("𠀀𠀁", "𠀂𠀃")):
            with self.subTest(last=last):
                self.assert_subtitles(
                    [first + last],
                    [{"word": first, "start": 0.0}, {"word": last, "start": 0.4}],
                    [(1, first + last, 0.0, 0.8)],
                )

    def test_final_kana_token_uses_character_duration(self):
        self.assert_subtitles(
            ["あいうえ"],
            [{"word": "あい", "start": 0.0}, {"word": "うえ", "start": 0.4}],
            [(1, "あいうえ", 0.0, 0.8)],
        )


@unittest.skipUnless(
    all(importlib.util.find_spec(name) for name in ("srt", "typer", "rich", "colorama")),
    "real subtitle file integration requires srt, typer, rich, colorama",
)
class SubtitleFileReviewTest(unittest.TestCase):
    def test_chinese_split_generates_complete_srt_file(self):
        from core.tools import srt_from_txt

        config = SimpleNamespace(file_save_txt=False, file_save_srt=True,
                                 file_save_merge=False, file_save_json=False)
        handler = load_definitions(
            "core/client/transcribe/result_handler.py", {"ResultHandler"}, re=re, Config=config,
            logger=logging.getLogger(__name__), srt_from_txt=srt_from_txt,
        )["ResultHandler"]
        tokens = list("甲乙丙丁戊己庚辛")
        message = SimpleNamespace(text="甲乙丙丁，戊己庚辛。", text_accu="", tokens=tokens,
                                  timestamps=[i * 0.2 for i in range(len(tokens))])
        with TemporaryDirectory() as directory:
            audio = Path(directory) / "transcript.wav"
            note = audio.with_suffix(".txt")
            note.write_bytes(b"existing notes\r\n")
            handler.save_results(audio, message)
            self.assertEqual(note.read_bytes(), b"existing notes\r\n")
            self.assertEqual(
                audio.with_suffix(".srt").read_text(encoding="utf-8"),
                "1\n00:00:00,000 --> 00:00:00,700\n甲乙丙丁\n\n"
                "2\n00:00:00,800 --> 00:00:01,600\n戊己庚辛\n\n",
            )


if __name__ == "__main__":
    unittest.main()
