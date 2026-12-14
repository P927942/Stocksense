"""Every Streamlit page must render without errors on the committed artefacts."""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted((ROOT / "app" / "views").glob("*.py"))
PAGES = [p for p in PAGES if p.name != "__init__.py"]


@pytest.mark.skipif(not (ROOT / "app_data" / "summary.json").exists(), reason="run the pipeline first")
@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_renders(page):
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(page), default_timeout=120)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
