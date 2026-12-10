import sys
import io
import unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"tools"))
from hh_gateway_helper import runtime_id, remote_code, Manager, exec_command, exec_diagnostics, helper_origin_allowed

class HelperTest(unittest.TestCase):
    def test_exact_website_origins(self):
        for origin in ("https://harvest-hawk.atkhan.info","https://harvesthawk-gpu-gateway-dev.drop-in-26c.workers.dev"):
            self.assertTrue(helper_origin_allowed("127.0.0.1:8768",origin))
        for origin in (None,"null","http://harvest-hawk.atkhan.info","https://harvest-hawk.atkhan.info.evil.example","https://other.workers.dev"):
            self.assertFalse(helper_origin_allowed("127.0.0.1:8768",origin))
        self.assertFalse(helper_origin_allowed("evil.example:8768","https://harvest-hawk.atkhan.info"))

    def test_exact_named_runtime(self):
        out="[harvesthawk] gpu-l4-old | Hardware: L4\n[?] gpu-t4-other | Hardware: T4\n[hh-v2-123456abcdef] gpu-l4-new | Hardware: L4"
        self.assertEqual(runtime_id("hh-v2-123456abcdef",out),"gpu-l4-new")
        self.assertIsNone(runtime_id("hh-v2-123456abcdee",out))
        with self.assertRaises(ValueError):
            runtime_id("harvesthawk",out)
    def test_exec_timeout_and_safe_diagnostics(self):
        self.assertEqual(exec_command("colab","hh-v2-123456abcdef"),["colab","exec","-s","hh-v2-123456abcdef","--timeout","0"])
        result=set()
        sensitive="f"*64
        exec_diagnostics(io.StringIO("TimeoutError: silence "+sensitive+"\nHarvestHawk agent ended: APIError\n"),result)
        self.assertEqual(result,{"CLI execution timeout reported","Agent exception: APIError"})
        self.assertNotIn(sensitive,str(result))

    def test_agent_bootstrap_syntax(self):
        code=remote_code("12345678-1234-4234-8234-123456789abc","a"*64)
        compile(code,"<bootstrap>","exec")
        self.assertIn("run_registered",code)
        self.assertNotIn("GPU_SESSION_ADMIN_TOKEN",code)
        self.assertNotIn("cloudflared",code)

class AllocationErrorTest(unittest.TestCase):
    def test_google_status_is_sanitized(self):
        from hh_gateway_helper import cli_error
        for code in (401,403,429,500,502,503,504):
            message=cli_error(("new",),1,"Backend returned HTTP "+str(code)+" while allocating L4. credential=DO_NOT_REVEAL")
            self.assertIn("HTTP "+str(code),message)
            self.assertNotIn("DO_NOT_REVEAL",message)
        self.assertIn("temporarily unavailable",cli_error(("new",),1,"Backend returned HTTP 503 while allocating L4"))
        self.assertIn("compute units",cli_error(("new",),1,"Insufficient compute units"))
        self.assertNotIn("DO_NOT_REVEAL",cli_error(("new",),1,"DO_NOT_REVEAL"))

if __name__=="__main__":
    unittest.main()
