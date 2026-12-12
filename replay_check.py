import sys,io
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from pathlib import Path
data=Path(sys.argv[1]).read_bytes()
def camera(*args,**kw):
    return io.BytesIO(data)
with patch("streamlit.camera_input",camera):
    a=AppTest.from_file("app.py",default_timeout=180).run()
    a.checkbox[0].check().run()
    def click(name):
        next(x for x in a.button if x.label==name).click().run()
        print([x.value for x in a.error],a.exception,flush=True)
    click("Enroll")
    click("Evaluate")
    print(a.session_state["log"])
    assert "liveness" in a.session_state["log"][-1]["decision"]
