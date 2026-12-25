import json,os,subprocess,sys,tempfile,unittest,wave
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
NAMES=['Zażółć gęślą jaźń','Мой мир 世界','クリップ','ภาพ 🎮 é']

class WorkerTests(unittest.TestCase):
    def request(self,data,ascii_only=False):
        env=dict(os.environ,PYTHONUTF8='0',PYTHONIOENCODING='cp1250:strict')
        p=subprocess.run([sys.executable,'-u',str(ROOT/'backend'/'worker.py'),'--root',str(ROOT)],
                         input=(json.dumps(data,ensure_ascii=ascii_only)+'\n').encode(),capture_output=True,env=env)
        return json.loads(p.stdout.splitlines()[-1])
    def test_non_english_folder_and_file_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in NAMES:
                source=Path(tmp)/name/(name+'.wav');source.parent.mkdir()
                with wave.open(str(source),'wb') as w:
                    w.setnchannels(2);w.setsampwidth(2);w.setframerate(48000);w.writeframes(np.zeros(9600,np.int16).tobytes())
                for ascii_only in [False,True]:
                    r=self.request(dict(command='media_info',source=str(source),work=str(Path(tmp)/name/'work')),ascii_only)
                    self.assertEqual(r['type'],'result',r);self.assertEqual(r['audio_tracks'][0]['channels'],2)

if __name__=='__main__': unittest.main()
