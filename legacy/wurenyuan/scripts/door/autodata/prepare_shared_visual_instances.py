#!/usr/bin/env python3
"""Instance immutable link visuals; keep articulation/collision and door-panel materials editable."""
import argparse,json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from arx_door.autodata.b2arx_shared_scene import write_visual_instance
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
report={}
for name in ('robot','door','workcell'):
 report[name] = write_visual_instance(name, a.source/(name+'.usd'), a.output/(name+'.usda'))
(a.output/'report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))
