"""Finish this active run after all untouched tasks; no scheduling or retraining loop."""
import sys,time,json,subprocess
sys.dont_write_bytecode=True
from registry import HERE,OUT
def main():
    while True:
        result=json.loads((OUT/'runtime.json').read_text(encoding='utf-8'))
        if len(result['states'])==24:
            assert sum(v=='complete' for v in result['states'].values())==23
            break
        failures=list((OUT/'audit').glob('*.failure.json'))
        assert len(failures)==1,'Unexpected failure; no retry'
        time.sleep(10)
    for script in ['restart_authorized.py','audit.py','plot_curves.py','analysis.py']:
        print('FINALIZATION',script,flush=True)
        subprocess.run([sys.executable,'-B',str(HERE/script)],cwd=HERE.parent,check=True)
    print('FINALIZATION_COMPLETE',flush=True)
if __name__=='__main__':main()
