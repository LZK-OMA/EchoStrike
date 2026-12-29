"""用虚构窗口检查正式评测后的整段汇总。"""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from report.callout_tables_zh import checked, collect, player_batch, restore, table


def row(key):
    return dict(id=key, match="demo", sha256="digest", duration_ms=700, raw_text="原" + key)


def arm(keys, mapped):
    return dict(ids=keys, mapped=mapped)


def correction():
    return SimpleNamespace(correct=lambda text: ("改" + text, []),
                           parser=SimpleNamespace(parse=lambda text: [text]))


class TablesTests(unittest.TestCase):
    def test_merge_mapping_preserves_fallback_empty_and_correction(self):
        baseline = [row(x) for x in "abc"]
        groups = [["b", "c"], ["a"]]
        left = [arm(keys, ["原" + x for x in keys]) for keys in groups]
        right = [arm(groups[0], None), arm(groups[1], [""])]
        arms = dict(independent=left, merged=right)
        out = restore(groups, arms, baseline, correction(), False)
        self.assertEqual([r["text"] for r in out], ["原b", "原c", ""])
        fixed = restore(groups, arms, baseline, correction(), True)
        self.assertEqual([r["calls"] for r in fixed], [["改原b"], ["改原c"], ["改"]])
        for invalid in (dict(merged=[arm(["c", "b"], None), right[1]]),
                        dict(merged=[arm(groups[0], ["缺项"]), right[1]]),
                        dict(independent=[arm(groups[0], ["错", "原c"]), left[1]])):
            with self.assertRaises(ValueError):
                restore(groups, {**arms, **invalid}, baseline, correction(), True)

    def test_incomplete_run_never_reads_references(self):
        from pathlib import Path
        with patch("report.callout_tables_zh.read_json", return_value={"state": "running"}), \
                patch("report.callout_tables_zh.read_lines") as read:
            with self.assertRaises(ValueError):
                collect(Path("fixture"))
            read.assert_not_called()

    def test_aggregate_has_no_clip_data(self):
        calls = [dict(location="mid", count=None)]
        refs = [dict(id="hidden", match="demo", status="ok", calls=calls,
                     transcript="虚构字幕", has_location=True)]
        preds = [dict(row("hidden"), text="虚构字幕", calls=calls)]
        identity = {("demo", "hidden"): ("digest", 700)}
        result = checked(refs, preds, None, identity)
        rendered = "\n".join(table({"示例": result}))
        self.assertIn("1/1 | 100.00%", rendered)
        self.assertNotIn("虚构字幕", rendered)
        self.assertNotIn("hidden", rendered)
        with self.assertRaises(ValueError):
            checked(refs, preds, None, {})
        with self.assertRaises(ValueError):
            checked(refs, preds, dict(result["transcription"], tp=2), identity)

    def test_batch_uses_sealed_reference_identities_even_without_digests_in_labels(self):
        calls = [dict(location="mid", count=None)]
        refs = [dict(id="masked", match="demo", status="ok", calls=calls),
                dict(id="review", match="demo", status="review", calls=[])]
        base = [dict(row(key), sha256="hash-" + key) for key in ("other", "review", "masked")]
        predictions = [dict(base[2], calls=calls), dict(base[1], calls=[])]
        value = player_batch(refs, predictions, base, 2)
        self.assertEqual(value["all"]["exact"], 1)
        self.assertEqual(value["all"]["review"], 1)
        self.assertNotIn("transcription", value)
        summary = "\n".join(table({"单列": value}))
        self.assertNotIn("masked", summary)
        self.assertIn("1/1 | 100.00%", summary)
        self.assertTrue(summary.endswith("— |"))
        for invalid in (predictions[:1], predictions + [dict(base[0], calls=[])],
                        [predictions[0], dict(predictions[1], sha256="changed")],
                        [dict(predictions[0], duration_ms=1234), predictions[1]]):
            with self.assertRaises(ValueError):
                player_batch(refs, invalid, base, 2)
        for partial, original in ((refs[:1], base), (refs, base[:2])):
            with self.assertRaises(ValueError):
                player_batch(partial, predictions, original, 2)

    def test_batch_must_be_fixed_before_loading_references(self):
        from pathlib import Path
        with patch("report.callout_tables_zh.read_json") as read:
            for player, batch in ((None, "05"), (Path("bound.jsonl"), "../labels")):
                with self.assertRaises(ValueError):
                    collect(Path("fixture"), player=player, batch=batch)
            read.assert_not_called()
