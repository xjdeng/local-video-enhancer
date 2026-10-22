"""Explicit benchmark artifacts only; never used as processing history."""
import argparse
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from enhancer.media import inspect, plan
from enhancer.pipeline import process


def measure(source, output, order, target_short=1080):
    samples=[]; stop=threading.Event()
    def monitor():
        while not stop.is_set():
            try:
                p=subprocess.run(["nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits"],capture_output=True,text=True,timeout=3)
                if p.returncode==0: samples.append(int(p.stdout.strip().splitlines()[0]))
            except (OSError,ValueError,subprocess.TimeoutExpired): pass
            stop.wait(0.25)
    thread=threading.Thread(target=monitor,daemon=True); thread.start()
    started=time.perf_counter()
    try:
        m=inspect(source); wanted=plan(m,target_short)
        process(m,wanted,output,order=order)
        return {"source":str(source),"output":str(output),"order":order,
                "seconds_including_worker_start_mux_validation":round(time.perf_counter()-started,3),
                "gpu_total_peak_mib":max(samples) if samples else None,
                "gpu_total_first_sample_mib":samples[0] if samples else None,
                "input":[m.width,m.height,str(m.fps),m.duration],
                "output_properties":[wanted.width,wanted.height,str(wanted.fps)],
                "approx_output_fps_end_to_end":round(m.duration*float(wanted.fps)/(time.perf_counter()-started),3)}
    finally: stop.set(); thread.join(timeout=4)


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("input",type=Path); parser.add_argument("output",type=Path)
    parser.add_argument("--order",default="rife-vsr"); parser.add_argument("--target-short",type=int,default=1080)
    a=parser.parse_args(); a.output.parent.mkdir(parents=True,exist_ok=True)
    result=measure(a.input,a.output,a.order,a.target_short)
    a.output.with_suffix(".benchmark.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result,indent=2))
