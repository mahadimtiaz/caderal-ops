# Roll number: [roll number]   Date: 2026-12-29   (written with help from Claude, an AI assistant)
"""Runs every step in order. python run_all.py          full run
                              python run_all.py --quick  short run (fewer epochs, images and settings; saves to results_quick/)"""
import subprocess, sys, time
from pathlib import Path
S = Path(__file__).parent / "src"; t0 = time.time()
for n in ("task1_data", "task2_eda", "task3_prep", "task4_scratch", "task5_evaluate", "task6_tuning", "task7_unsupervised", "task8_keras", "task8_torch", "task8_cnn", "task9_test"):
    print(f"\n===== {n} =====", flush=True); t = time.time()
    if subprocess.call([sys.executable, str(S / f"{n}.py"), *sys.argv[1:]]): sys.exit(f"{n} failed")
    print(f"({time.time() - t:.0f} s)", flush=True)
print(f"\nFinished in {time.time() - t0:.0f} s")
