import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
import hh_cloud_helper as cloud
import hh_gateway_helper as legacy

class CloudHelperTest(unittest.TestCase):
    def test_scoped_provision_and_public_snapshot(self):
        class Fake:
            def request(self,method,path,body):
                assert method=="POST" and path=="/v3/provision"
                assert body=={"command":"command"}
                return {"id":"session","owner":"secret","agent":"secret","expires":123}
        with patch.object(legacy,"read_record",return_value=None):
            m=cloud.CloudManager(Fake())
        with self.assertRaises(RuntimeError):m.provision()
        m.command_id="command"
        self.assertEqual(m.provision()["id"],"session")
        m.record={"id":"session","owner":"not-for-cloud-snapshot","expires":123,"name":"hh-v2-123456abcdef","gpu":"L4"}
        snap=m.cloud_snapshot()
        self.assertEqual(snap["sessionId"],"session")
        self.assertNotIn("owner",str(snap))
        self.assertNotIn("secret",str(snap))
    def test_start_guard(self):
        with patch.object(legacy,"read_record",return_value=None):
            m=cloud.CloudManager(None)
        m.state="ready"
        with self.assertRaises(RuntimeError):m.start_command({"id":"command","gpu":"L4"})
if __name__=="__main__":unittest.main()
