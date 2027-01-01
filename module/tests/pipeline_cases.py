"""Integration and negative controls for check.py --refit (requires NumPy)."""

from __future__ import annotations

import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from sqlite3 import connect
from threading import Event
from unittest.mock import patch

import numpy as np

from collector.core import demo, pages, plan, store
from module.tools import audit_pipeline as audit
from module.tools import score_archive


class PipelineChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = audit.matrix.load()

    def test_future_cut_rejected(self):
        z = self.data
        cuts = z.cut.copy()
        cuts[z.lookup[0]] = z.ds.moment[z.ds.launch[0]]
        with patch.object(z, "cut", cuts), self.assertRaisesRegex(ValueError, "clock"):
            audit.chronology(z)

    def test_swapped_label_rejected(self):
        z = self.data
        labels = z.Y.copy()
        key = z.lookup[0], 1, z.j[0]
        labels[key] = 1 - labels[key]
        with patch.object(z, "Y", labels), self.assertRaisesRegex(ValueError, "Label"):
            audit.targets(z)

    def test_selection_checks_stakes_even_when_count_matches(self):
        from ton_v3_plus.audit import SCORES

        with np.load(SCORES, allow_pickle=False) as scores:
            picks = scores["selected"].copy()
            promoted = scores["promoted"]
        picks[0] += 1
        with self.assertRaisesRegex(ValueError, "stake"):
            audit.selection(self.data, {"selected": picks, "promoted": promoted})

    def test_prediction_drift_on_unselected_profile_rejected(self):
        from ton_v3_plus.audit import SCORES

        with np.load(SCORES, allow_pickle=False) as scores:
            promoted = scores["promoted"]
            picks = scores["selected"]
        self.assertNotIn(0, picks)
        promoted[0, 0] += 0.001
        with self.assertRaisesRegex(ValueError, "profile values"):
            audit.selection(self.data, {"selected": picks, "promoted": promoted})

    def test_feature_reordering_outside_sample_rejected(self):
        # matrix.project tests a 37-row sample. Corrupt only an unsampled row
        # and verify the full pipeline check also sees the serving mismatch.
        project = audit.matrix.project

        def modified(z, name):
            x = project(z, name)
            x[1, 0] += 1
            return x

        cfg = audit.portable.configuration()[0]
        with (
            patch.object(audit.matrix, "project", modified),
            self.assertRaisesRegex(ValueError, "row 1"),
        ):
            audit.feature_layout(self.data, cfg)


class ArchiveForecast(unittest.TestCase):
    def test_separate_factory_and_master_plans_at_80(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            demo.run(base / "factory", Event(), log=lambda _: None)
            factory = base / "factory/demo.sqlite3"
            raw = pages.unpack((demo.SAMPLE / "second.bin").read_bytes())
            tx = pages.decode(raw)["transactions"][0]
            account, t = tx["account"], tx["now"]
            # The +15 archive is insufficient even when the master went quiet.
            with self.assertRaises(plan.ArchiveError):
                score_archive.score(demo.CONFIG, factory, account, 80)
            config = base / "master.toml"
            (base / "master.csv").write_text(
                f"account,start_utc,end_utc\n{account},{plan.utc(t)},{plan.utc(t + 80)}\n",
                encoding="utf-8",
            )
            config.write_text(
                '[dataset]\naccounts="master.csv"\nshards=1\n'
                "[worker]\nthreads=1\nrequests_per_second=1\nlimit_mib=64\n",
                encoding="utf-8",
            )
            selected = plan.load(config)
            master = base / "master.sqlite3"
            with closing(connect(master)) as con, con:
                store.init(con, selected, 1, "demo")
                work = pages.Work(selected.jobs[0])
                store.save(con, work, pages.page(work, raw))
            reply = score_archive.score(config, master, account, 80, demo.CONFIG, factory)
            self.assertTrue(reply["available"])
            self.assertEqual(reply["clock"], (80, 85, 245))
            self.assertIsNone(reply["policy_stake_nanoton"])
            self.assertFalse(reply["execution_allowed"] or reply["trading_signal"])
            self.assertEqual(reply["archive"]["master"]["end_utc_exclusive"], t + 80)
            self.assertEqual(reply["archive"]["factory"]["end_utc_exclusive"], t + 15)
            self.assertEqual(reply["network_requests"], 0)
