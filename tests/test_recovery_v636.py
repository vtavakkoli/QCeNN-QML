import os,sys,time,tempfile,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import recover_qcenn32_v636 as r

class RecoveryTests(unittest.TestCase):
    def test_timeout_and_exit(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'worker.log'; t=time.monotonic()
            st,rc=r.supervised([sys.executable,'-c','import time; time.sleep(60)'],p,1,t+15,os.environ,heartbeat=.25)
            self.assertEqual(st,'TIMEOUT'); self.assertLess(time.monotonic()-t,10)
            st,rc=r.supervised([sys.executable,'-c','print("ok")'],p,3,time.monotonic()+5,os.environ)
            self.assertEqual((st,rc),('EXITED',0))
    def test_deadline(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(r.supervised([sys.executable,'-c','raise Exception()'],Path(d)/'log',3,time.monotonic()-1,os.environ),('DEADLINE',None))
    def test_seed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'s.py'; p.write_text('p.add_argument("--seed",default=20261209)'); self.assertEqual(r.default_seed(p),20261209)
