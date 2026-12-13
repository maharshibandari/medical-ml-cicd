"""The README table has to match a fresh run, so the numbers cannot drift silently."""

import re
from pathlib import Path

from medml import report

README = Path(__file__).resolve().parent.parent / "README.md"


def _published():
    text = README.read_text()
    values = {}
    for label in ("accuracy", "precision", "recall", "f1", "roc auc"):
        match = re.search(rf"\|\s*{label}\s*\|\s*([0-9.]+)", text)
        assert match, f"{label} missing from the README table"
        values[label] = float(match.group(1))
    return values


def test_readme_matches_a_fresh_run():
    result = report.run()
    published = _published()
    assert published["accuracy"] == round(result["accuracy"], 3)
    assert published["precision"] == round(result["precision"], 3)
    assert published["recall"] == round(result["recall"], 3)
    assert published["f1"] == round(result["f1"], 3)
    assert published["roc auc"] == round(result["roc_auc"], 3)
