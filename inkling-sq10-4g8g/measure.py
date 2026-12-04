"""One benchmark; sample device-wide VRAM every ~200 ms and measure child peak RSS."""
import resource
import subprocess
import sys
import tempfile
import pathlib

with tempfile.TemporaryDirectory() as tmp:
    gpu_path = pathlib.Path(tmp) / "gpu.txt"
    with gpu_path.open("w") as out:
        monitor = subprocess.Popen(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-lms", "200"],
            stdout=out, stderr=subprocess.DEVNULL,
        )
        try:
            code = subprocess.call(sys.argv[1:])
        finally:
            if monitor.poll() is None:
                monitor.terminate()
            monitor.wait()
    rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    samples = [int(line.strip()) for line in gpu_path.read_text().splitlines() if line.strip().isdigit()]
    print(f"peak_child_rss_kib={rss} peak_sampled_device_vram_mib={max(samples) if samples else 'unavailable'} exit={code}")
    if not samples:
        print("GPU measurement unavailable", file=sys.stderr)
    sys.exit(code)
