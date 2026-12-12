"""Desktop dictation recovery scenarios. GUI cases run in the Xvfb lifecycle job."""
import unittest
from unittest.mock import Mock, patch

from fork_client.transcripts import TranscriptHistory


class TranscriptHistoryTest(unittest.TestCase):
    def test_partial_text_is_replaced_without_creating_an_entry(self):
        history = TranscriptHistory()
        history.update_preview("mic-1", "即時")
        history.update_preview("mic-1", "即時聽寫")
        self.assertEqual(history.preview(), "即時聽寫")
        self.assertEqual(history.snapshot(), ())
        history.clear_preview("other")
        self.assertEqual(history.preview(), "即時聽寫")
        history.clear_preview("mic-1")
        self.assertEqual(history.preview(), "")

    def test_oldest_is_evicted_and_late_completions_do_not_reappear(self):
        history = TranscriptHistory()
        evicted = history.begin("old")
        for index in range(history.limit):
            history.begin(str(index))
        history.finish(evicted, "late", "done")
        entries = history.snapshot()
        self.assertEqual([e.original for e in entries], [str(i) for i in reversed(range(10))])

        pending = entries[0].number
        history.clear()
        next_id = history.begin("new dictation")
        history.finish(pending, "late after clear", "done")
        self.assertGreater(next_id, pending)
        self.assertEqual([e.result for e in history.snapshot()], ["new dictation"])

    def test_final_retains_raw_text_and_does_not_reorder_more_recent_result(self):
        history = TranscriptHistory()
        first = history.begin("koobernetes")
        history.begin("another phrase")
        history.finish(first, "Kubernetes", "已傳送輸入指令")
        newest, older = history.snapshot()
        self.assertEqual(newest.result, "another phrase")
        self.assertEqual((older.original, older.result), ("koobernetes", "Kubernetes"))
        self.assertIsNone(history.begin("  "))
        self.assertEqual(len(history.snapshot()), 2)


class TranscriptPanelTest(unittest.TestCase):
    def setUp(self):
        try:
            import tkinter as tk
            from fork_client.transcript_window import TranscriptPanel
        except ImportError as error:
            self.skipTest(str(error))
        try:
            self.window = tk.Tk()
        except tk.TclError as error:
            self.skipTest(str(error))
        self.addCleanup(self.window.destroy)
        self.history = TranscriptHistory()
        self.copy = Mock(return_value=True)
        self.panel = TranscriptPanel(self.window, self.history, self.copy)
        self.window.update()

    def test_preview_preserves_the_selected_draft_and_disappears_on_final(self):
        self.history.begin("已完成")
        self.panel.refresh()
        self.panel.editor.insert("end", "草稿")
        self.history.update_preview("mic-2", "新句")
        self.panel.refresh()
        self.assertIn("新句", self.panel.live_preview.cget("text"))
        self.assertEqual(self.panel.editor.get("1.0", "end-1c"), "已完成草稿")
        self.history.clear_preview("mic-2")
        self.panel.refresh()
        self.assertFalse(self.panel.live_preview.winfo_manager())

    def test_select_previous_edit_copy_and_clear_while_another_result_is_pending(self):
        first = self.history.begin("第一句原文")
        self.history.finish(first, "第一句整理結果", "無法確認原目標視窗")
        pending = self.history.begin("第二句原文")
        self.panel.refresh()
        self.panel.picker.selection_set(str(first))
        self.window.update()
        self.assertEqual(self.panel.status.cget("text"), "無法確認原目標視窗")
        self.assertEqual(self.panel.original.get("1.0", "end-1c"), "第一句原文")
        self.panel.editor.insert("end", "！")
        self.history.finish(pending, "第二句結果", "已傳送輸入指令")
        self.panel.refresh()
        self.panel.copy_button.invoke()
        self.copy.assert_called_once_with("第一句整理結果！")
        self.assertEqual(self.panel.notice.cget("text"), "已複製")
        self.assertEqual(self.history.snapshot()[1].result, "第一句整理結果")
        with patch("fork_client.transcript_window.messagebox.askyesno", return_value=True):
            self.panel.clear_button.invoke()
        self.assertFalse(self.history.snapshot())
        self.assertEqual(self.panel.editor.get("1.0", "end-1c"), "")
        self.assertTrue(self.panel.copy_button.instate(["disabled"]))

    def test_update_selected_result_preserves_edits_and_reports_copy_failure(self):
        pending = self.history.begin("嘗試")
        self.panel.refresh()
        self.panel.editor.insert("end", "修改")
        self.history.finish(pending, "LLM 結果", "自動輸入失敗")
        self.panel.refresh()
        self.assertEqual(self.panel.status.cget("text"), "自動輸入失敗")
        self.assertEqual(self.panel.editor.get("1.0", "end-1c"), "嘗試修改")
        self.copy.return_value = False
        self.panel.copy_button.invoke()
        self.assertIn("無法複製", self.panel.notice.cget("text"))

    def test_more_dictations_do_not_discard_a_draft_being_edited(self):
        self.history.begin("正在訂正")
        self.panel.refresh()
        self.panel.editor.insert("end", "的草稿")
        for index in range(self.history.limit):
            self.history.begin(str(index))
        self.panel.refresh()
        self.panel.copy_button.invoke()
        self.copy.assert_called_once_with("正在訂正的草稿")
        self.assertEqual(len(self.panel.entries), self.history.limit)
        self.panel.picker.selection_set(self.panel.picker.get_children()[0])
        self.panel.show_selected()
        self.panel.refresh()
        self.assertEqual(self.panel.entries, self.history.snapshot())

    def test_repeated_open_reuses_window_and_close_removes_its_refresh_timer(self):
        from fork_client.transcript_window import close_transcripts, show_transcripts

        previous_timers = self.window.tk.call("after", "info")
        for _ in range(3):
            show_transcripts(self.window, self.history, self.copy)
            opened = self.window.children["recent_transcripts"]
            show_transcripts(self.window, self.history, self.copy)
            self.assertIs(self.window.children["recent_transcripts"], opened)
            close_transcripts(self.window)
            self.assertNotIn("recent_transcripts", self.window.children)
            self.assertEqual(self.window.tk.call("after", "info"), previous_timers)
