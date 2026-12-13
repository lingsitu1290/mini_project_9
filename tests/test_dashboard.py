"""Every dashboard page renders without exceptions (Streamlit AppTest, synthetic DB)."""
import pytest
from streamlit.testing.v1 import AppTest

from conftest import ROOT

PAGES = ["Home", "Project Status", "Text Analysis", "Incidents", "Reports", "Resolutions", "Classification",
         "Projects", "Issue Links", "Metrics"]


@pytest.fixture
def app_env(db, settings, monkeypatch):
    from triage_copilot.config import get_settings
    monkeypatch.setenv("TC_DB_PATH", str(settings.db_path))
    monkeypatch.setenv("TC_PROJECTS", '["SPARK", "KAFKA", "HDFS", "HADOOP"]')
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(app_env, page):
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
    at.session_state["page"] = page
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value
