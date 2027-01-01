"""Portable checks of the documented entry points, evidence and local links."""

import json
import re
import subprocess
import sys
import unittest
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[2]


def run_json(*args):
    return json.loads(
        subprocess.check_output([sys.executable, "-ISB", *args], cwd=ROOT, timeout=90)
    )


def headings(path):
    titles = re.findall(r"^#+ (.+)$", path.read_text("utf-8"), flags=re.M)
    return {re.sub(r"[^\w -]", "", t.lower()).replace(" ", "-") for t in titles}


class RepositoryTests(unittest.TestCase):
    def test_links(self):
        for folder in (
            ROOT,
            ROOT / "collector",
            ROOT / "module",
            ROOT / "module/docs",
            ROOT / "module/docs/history",
            ROOT / "module/src",
        ):
            for path in folder.glob("*.md"):
                for link in re.findall(r"\]\(([^)\s]+)\)", path.read_text("utf-8")):
                    if link.startswith(("https://", "http://")):
                        continue
                    target, _, fragment = unquote(link).partition("#")
                    dest = (path.parent / target).resolve() if target else path
                    with self.subTest(file=path.name, link=link):
                        self.assertTrue(dest.is_relative_to(ROOT) and dest.exists(), str(dest))
                        if fragment and dest.suffix == ".md":
                            self.assertIn(fragment, headings(dest))

    def test_monthly_metrics(self):
        report = run_json("module/tools/metrics.py", "--json")
        self.assertFalse(report["execution_allowed"])
        self.assertEqual(
            report["rolling_total"],
            {
                "eligible": 7072,
                "watch": 323,
                "positive": 127,
                "nominal_up20": 94,
                "refused": 31,
                "unknown": 2,
            },
        )
        self.assertEqual(report["rolling"]["2026-12"]["eligible"], 1024)
        self.assertEqual(report["rolling"]["2026-12"]["watch"], 13)
        self.assertEqual(report["december_rolling_portfolio"]["attempts"], 4)
        self.assertEqual(report["december_rolling_portfolio"]["final_nanoton"], 9482036530)
        late = report["late_archive_by_day"]
        self.assertEqual(sum(r["eligible"] for r in late.values()), 502)
        self.assertEqual(sum(r["watch"] for r in late.values()), 0)
        self.assertEqual(late["2027-01-01"]["eligible"], 8)

    def test_plan_without_credentials(self):
        config = run_json("collector", "plan")
        self.assertEqual(config["shards"], {"1": 1, "2": 1})
        self.assertEqual(config["network_requests"], 0)
