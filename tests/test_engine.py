import contextlib,shutil,subprocess,tempfile,unittest
from pathlib import Path
from unittest import mock
import numpy as np
from backend import engine

FFMPEG=shutil.which('ffmpeg')

class WindowsPipe:
    def __init__(self,stream):self.read=stream.read;self.peek=stream.peek
    def seekable(self):return True
    def tell(self):return 0
    def seek(self,*_):raise OSError(22,'Invalid argument')

@unittest.skipUnless(FFMPEG,'FFmpeg is not installed')
class EngineTests(unittest.TestCase):
    def views(self,row,source,folder,*bounds):
        return [(pts,frame.to_ndarray()) for pts,frame in engine.read_views(source,folder,FFMPEG,row,*bounds,2,False)]
    def test_lanes_and_windows_pipes(self):
        real=engine.piped
        @contextlib.contextmanager
        def windows(*args):
            with real(*args) as stream:yield WindowsPipe(stream)
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'Zażółć 世界';folder.mkdir();source=folder/'クリップ.mp4'
            subprocess.run([FFMPEG,'-v','error','-f','lavfi','-i','testsrc2=s=640x360:r=60:d=5','-c:v','libx264',str(source)],check=True)
            row=engine.probe(source)
            whole=self.views(row,source,folder,0,0,None,None)
            self.assertEqual(len(whole),300)
            with mock.patch.object(engine,'piped',windows):
                lane=self.views(row,source,folder,0,96,192,240)
            self.assertEqual(len(lane),96)
            for (a,x),(b,y) in zip(whole[96:192],lane):
                self.assertAlmostEqual(a,b,places=6);np.testing.assert_array_equal(x,y)

if __name__=='__main__': unittest.main()
