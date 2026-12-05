"""Runs one paper-2 training command under paper 1's machine rules (ECCV_RAW_Adapter/paper_tools/protocol.py): the same machine-wide
lock (one training job on the machine), start only below GPU 75 C / CPU 75 C, the whole process group paused at GPU 83 C / CPU 85 C
and resumed below 75 / 75 C, 4 CPU threads, nice 10. Thresholds, lock file and temps() are imported from protocol.py, not copied.

    ~/miniconda3/envs/openmmlab/bin/python tools/run_job.py --name <run> -- python -m rawcodec.train ... --out runs/<run>

Hold: a job whose name starts with a line of runs/HOLD waits before it starts (e.g. detection runs until the gate thresholds are
committed, supervisor review v1.2 N5).
"""
import argparse, fcntl, os, signal, subprocess, sys, time

PROTO = "/media/basem/Collection/Work/Academic/PHDWork/PHD_Topics/DualNeuralCVISP/ECCV_RAW_Adapter/paper_tools"
sys.path.insert(0, PROTO)
import protocol as P  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("cmd", nargs=argparse.REMAINDER)
    g = ap.parse_args()
    cmd = g.cmd[1:] if g.cmd and g.cmd[0] == "--" else g.cmd
    os.makedirs(os.path.join(HERE, "runs", g.name), exist_ok=True)
    logf = open(os.path.join(HERE, "runs", "jobs.log"), "a")

    def log(s):
        line = time.strftime("%Y-%m-%d %H:%M:%S ") + f"{g.name}: {s}"
        print(line, flush=True); logf.write(line + "\n"); logf.flush()

    hold = os.path.join(HERE, "runs", "HOLD")              # one name prefix per line: matching jobs wait until the line is removed
    def held():
        try:
            return any(l.strip() and g.name.startswith(l.strip()) for l in open(hold))
        except FileNotFoundError:
            return False
    if held():
        log(f"held by {hold}; waiting")
        while held():
            time.sleep(60)
        log("hold released")

    lockf = open(P.LOCK, "w")
    try:
        fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        log("another training job holds the machine lock; waiting")
        fcntl.flock(lockf, fcntl.LOCK_EX)
    try:
        while True:
            gt, ct = P.temps()
            if gt < P.START_GPU and ct < P.START_CPU:
                break
            log(f"waiting to cool (GPU {gt} C, CPU {ct} C)"); time.sleep(30)
        env = dict(os.environ, OMP_NUM_THREADS=P.THREADS, MKL_NUM_THREADS=P.THREADS, OPENBLAS_NUM_THREADS=P.THREADS,
                   NUMEXPR_NUM_THREADS=P.THREADS, TF_CPP_MIN_LOG_LEVEL="3")
        out = open(os.path.join(HERE, "runs", g.name, "stdout.log"), "a")
        log("start: " + " ".join(cmd))
        p = subprocess.Popen(["nice", "-n", "10"] + cmd, cwd=HERE, stdout=out, stderr=subprocess.STDOUT, env=env,
                             start_new_session=True)
        pgid = os.getpgid(p.pid); paused = False
        while p.poll() is None:
            time.sleep(P.POLL_S)
            gt, ct = P.temps()
            if not paused and (gt >= P.PAUSE_GPU or ct >= P.PAUSE_CPU):
                os.killpg(pgid, signal.SIGSTOP); paused = True; log(f"PAUSED (GPU {gt} C, CPU {ct} C)")
            elif paused and gt < P.RESUME_GPU and ct < P.RESUME_CPU:
                os.killpg(pgid, signal.SIGCONT); paused = False; log(f"resumed (GPU {gt} C, CPU {ct} C)")
        log(f"finished, exit {p.returncode}")
        sys.exit(p.returncode)
    finally:
        fcntl.flock(lockf, fcntl.LOCK_UN); lockf.close()


if __name__ == "__main__":
    main()
