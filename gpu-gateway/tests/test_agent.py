import sys
import tempfile
import unittest
from pathlib import Path
import zipfile
import hashlib

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
from gpu_agent import Runner, verify_dataset


class TransferTest(unittest.TestCase):
    def test_dataset_validation(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"data.zip"
            with zipfile.ZipFile(p,"w") as z:
                z.writestr("images/a.png",b"data")
                z.writestr("instances/a.png",b"mask")
            verify_dataset(p)
            with zipfile.ZipFile(p,"a") as z:
                z.writestr("../bad.txt",b"bad")
            with self.assertRaises(ValueError):
                verify_dataset(p)

    def test_model_transfer(self):
        class Fake:
            def __init__(self):
                self.parts=[]
                self.committed=False
            def request(self,method,path,body=None,raw=None,headers=None,binary=False):
                if path=="/model/begin":
                    return {"parts":[]}
                if path=="/model/0":
                    self.parts.append(raw)
                    assert headers["X-HH-SHA256"]==hashlib.sha256(raw).hexdigest()
                    return {"ok":True}
                if path=="/model/commit":
                    self.committed=True
                    return {"complete":True}
                raise AssertionError(path)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"model.zip"
            p.write_bytes(b"small model")
            api=Fake()
            runner=Runner(api,{"name":"test"},d)
            runner.upload({"id":"job"},p)
            self.assertTrue(api.committed)
            self.assertEqual(api.parts,[b"small model"])


if __name__=="__main__":
    unittest.main()
