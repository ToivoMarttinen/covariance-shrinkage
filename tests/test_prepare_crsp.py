"""Synthetic tests: no licensed CRSP observations are included."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from prepare_crsp import COLUMNS, prepare, sha256_file


def row(permno="10001", date="2014-12-31", **changes):
    result = dict.fromkeys(COLUMNS, "")
    result.update({
        "PERMNO": permno, "PERMCO": "9001", "DlyCalDt": date,
        "SecInfoStartDt": "2010-01-01", "SecInfoEndDt": "2025-12-31",
        "PrimaryExch": "N", "ConditionalType": "RW", "TradingStatusFlg": "A",
        "USIncFlg": "Y", "IssuerType": "CORP", "SecurityType": "EQTY",
        "SecuritySubType": "COM", "ShareType": "NS", "Ticker": "TEST",
        "DlyDelFlg": "N", "DlyPrc": "-10", "DlyCap": "100",
        "DlyRet": "0.01", "DlyRetMissFlg": "NA", "DlyRetDurFlg": "D3",
        "ShrOut": "10",
    })
    result.update(changes)
    return result


class PreparationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "raw"
        self.source.mkdir()

    def write(self, name, rows):
        path = self.source / name
        pd.DataFrame(rows, columns=COLUMNS).to_csv(path, index=False)
        return path

    def run_prepare(self, name="prepared", chunksize=2):
        with contextlib.redirect_stdout(io.StringIO()):
            return prepare(self.source, self.root / name, chunksize=chunksize)

    def load_output(self, name):
        return pd.concat([
            pd.read_parquet(path)
            for path in sorted((self.root / name).glob("*.parquet"))
        ], ignore_index=True).sort_values(["PERMNO", "DlyCalDt"]).reset_index(drop=True)

    def test_cross_file_duplicates_missing_and_delisting_are_preserved(self):
        regular = row()
        missing = row("10002", DlyRet="", DlyRetMissFlg="NT")
        delisted = row("10003", DlyRet="-1", DlyDelFlg="Y",
                       TradingStatusFlg="D", SecurityType="N/A")
        next_year = row(date="2015-01-02", DlyRet="0.02")
        first = self.write("a.csv.gz", [regular, missing, regular, delisted])
        second = self.write("b.csv", [delisted, next_year, missing])
        before = {p.name: sha256_file(p) for p in [first, second]}
        report = self.run_prepare()
        data = self.load_output("prepared")
        self.assertEqual(report["raw_rows"], 7)
        self.assertEqual(report["total"]["rows"], 4)
        self.assertEqual(report["exact_duplicates_removed"], 3)
        self.assertEqual(report["total"]["missing_numeric"]["DlyRet"], 1)
        self.assertEqual(report["total"]["delisting_rows"], 1)
        self.assertEqual(report["total"]["observed_dates"], 2)
        self.assertEqual(set(report["years"]), {"2014", "2015"})
        self.assertEqual(data["DlyRetMissFlg"].eq("NA").sum(), 3)
        self.assertEqual(data["SecurityType"].eq("N/A").sum(), 1)
        self.assertEqual(data["DlyRetDurFlg"].eq("D3").sum(), 4)
        self.assertTrue(data["DlyPrc"].eq(-10).all())  # no arbitrary price correction
        self.assertTrue(data["PERMNO"].map(lambda value: isinstance(value, str)).all())
        self.assertTrue((self.root / "prepared" / "audit.json").is_file())
        self.assertEqual(before, {p.name: sha256_file(p) for p in [first, second]})

    def test_results_do_not_depend_on_chunk_size(self):
        records = [row(str(10000+i), DlyRet="" if i == 0 else "0.02") for i in range(7)]
        self.write("a.csv", records + records[:4])
        first = self.run_prepare("small", 1)
        second = self.run_prepare("large", 8)
        pd.testing.assert_frame_equal(self.load_output("small"), self.load_output("large"))
        self.assertEqual(first["total"], second["total"])
        self.assertEqual(first["exact_duplicates_removed"], second["exact_duplicates_removed"])

    def test_conflicting_duplicate_aborts_without_publishing_partial_output(self):
        self.write("a.csv", [row()])
        self.write("b.csv", [row(DlyRet="0.02")])
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            self.run_prepare(chunksize=1)
        self.assertFalse((self.root / "prepared").exists())
        self.assertEqual(list(self.root.glob(".crsp-prep-*")), [])

    def test_conflict_in_non_numeric_metadata_also_aborts(self):
        self.write("a.csv", [row(), row(Ticker="DIFFERENT")])
        with self.assertRaisesRegex(ValueError, "Conflicting duplicate"):
            self.run_prepare(chunksize=10)

    def test_malformed_dates_numbers_identifiers_and_schema_fail(self):
        variants = [
            row(date=""), row(date="2014-02-30"), row(permno=""),
            row(DlyRet="not-a-return"), row(DlyRet="inf"),
        ]
        for record in variants:
            with self.subTest(record=record):
                self.write("a.csv", [record])
                with self.assertRaises((ValueError, TypeError)):
                    self.run_prepare()
                self.assertFalse((self.root / "prepared").exists())
        pd.DataFrame([row()]).drop(columns=["DlyRet"]).to_csv(self.source / "a.csv", index=False)
        with self.assertRaisesRegex(ValueError, "schema"):
            self.run_prepare()

    def test_existing_output_is_untouched(self):
        self.write("a.csv", [row()])
        target = self.root / "prepared"
        target.mkdir()
        sentinel = target / "keep.txt"
        sentinel.write_text("keep me", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "already exists"):
            self.run_prepare()
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep me")

    def test_query_record_is_archived_with_its_exact_hash(self):
        source = self.write("stock.csv", [row()])
        note = self.root / "record.md"
        note.write_text("Test source vintage", encoding="utf-8")
        output = self.root / "with-record"
        with contextlib.redirect_stdout(io.StringIO()):
            report = prepare(source, output, source_record=note)
        self.assertEqual(report["source_record"]["sha256"], sha256_file(note))
        self.assertEqual((output / report["source_record"]["name"]).read_bytes(), note.read_bytes())

    def test_empty_input_and_nonpositive_chunk_size_fail(self):
        with self.assertRaisesRegex(ValueError, "No CSV"):
            self.run_prepare()
        self.write("a.csv", [row()])
        with self.assertRaisesRegex(ValueError, "positive"):
            self.run_prepare(chunksize=0)


if __name__ == "__main__":
    unittest.main()
