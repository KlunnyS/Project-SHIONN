"""User-run, self-paced calibration with fresh paths; never launches Portal 2."""
import argparse
import json
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',default='DP-1')
    parser.add_argument('--recording-root',type=Path,default=Path('model_attempts/control_timing_20261117'))
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args(argv)
    root=Path(__file__).resolve().parents[2]
    session=args.recording_root.resolve()/datetime.now().strftime('calibration_%Y%m%d_%H%M%S_%f')
    command=[sys.executable,str(root/'record_recovery.py'),
        '--map','dataset_test1','--load-map','--manual-focus','--session-controls',
        '--disable-chamber-timeout','--max-seconds','30','--fps','24',
        '--width','1920','--height','1080','--output',args.output,
        '--episodes-root',str(session/'episodes'),'--input-timing-trace',str(session/'input_trace.json'),
        '--result-file',str(session/'result.json')]
    if args.plan_only:
        print(json.dumps({'mode':'plan_only_no_gameplay','command':shlex.join(command),'session':str(session)},indent=2))
        return 0
    session.mkdir(parents=True,exist_ok=False)
    print('Focus Portal and press P when prompted. Then, at your own pace: left and stop; '
          'right and stop; W briefly and release; a quick W tap. Rest until it ends. No counting.',flush=True)
    print(f'Calibration output: {session}',flush=True)
    return subprocess.run(command,check=False).returncode


if __name__=='__main__':raise SystemExit(main())
