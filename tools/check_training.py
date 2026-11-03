"""Read-only fixed-protocol generation trend and epoch-budget report."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from radar_diffusion.selection import read_events, training_status


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    result=training_status(read_events(args.run/'metrics.jsonl'))
    text=json.dumps(result,indent=2)
    print(text)
    if args.output:
        args.output.write_text(text+'\n')


if __name__=='__main__':
    main()
