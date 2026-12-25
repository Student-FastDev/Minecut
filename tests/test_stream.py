import sys,unittest
from concurrent.futures import Future
from pathlib import Path
import av
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'model'/'code'))
from stream_data import StreamWindows

def lanes(total,limit,ranges,batch):
    audio=Future();audio.set_result((np.arange(total*3)[:,None].astype(np.float32),0.0))
    def views(start,end):
        for i in range(max(0,start-24),total if end>=limit else min(total,end+24)):
            frame=np.full((160,384,3),i%251,np.uint8)
            yield i/60,av.VideoFrame.from_ndarray(frame,format='rgb24')
    media=dict(views=views,offset=0,limit=limit)
    result={}
    for start,end in ranges:
        for b in StreamWindows(media,audio,start,end,batch):
            for j in range(b['count']):
                window=slice(48*j,48*j+96)
                result[b['start']+48*j]=(b['images'][window,0,0,0].copy(),b['audio'][window].copy(),b['pts'][48*j:48*j+48])
    return result

class StreamTests(unittest.TestCase):
    def test_lanes_match_one_continuous_pass(self):
        for total in [1,30,96,480,1000]:
            whole=lanes(total,total,[(0,total)],3)
            self.assertEqual(sum(len(x[2]) for x in whole.values()),total)
            for batch in [1,4,8]:
                size=192
                split=lanes(total,total,[(x,min(total,x+size)) for x in range(0,total,size)],batch)
                self.assertEqual(sorted(split),sorted(whole))
                for start in whole:
                    for a,b in zip(whole[start],split[start]):np.testing.assert_array_equal(a,b)
    def test_window_context_and_padding(self):
        first=lanes(200,200,[(0,200)],2)[0][0]
        self.assertTrue((first[:24]==first[24]).all());self.assertEqual(int(first[95]),71)
    def test_overestimated_length_leaves_empty_lanes(self):
        split=lanes(300,600,[(0,192),(192,384),(384,600)],4)
        self.assertEqual(sum(len(x[2]) for x in split.values()),300)

if __name__=='__main__': unittest.main()
