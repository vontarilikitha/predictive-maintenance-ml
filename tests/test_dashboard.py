from pathlib import Path
import pytest
from streamlit.testing.v1 import AppTest

APP=Path(__file__).resolve().parents[1]/"app.py"

@pytest.mark.parametrize("page",["Overview","Model comparison","Sensor assessment","Data exploration","Methodology"])
def test_dashboard(page):
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    assert not at.exception
    at.sidebar.radio[0].set_value(page).run()
    assert not at.exception

def test_assessment():
    at=AppTest.from_file(str(APP),default_timeout=30).run()
    at.sidebar.radio[0].set_value("Sensor assessment").run()
    at.button[0].click().run(timeout=30)
    assert not at.exception
    assert any(m.label=="Model score" for m in at.metric)
