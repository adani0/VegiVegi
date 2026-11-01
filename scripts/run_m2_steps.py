"""Eight M1 -> M2 steps; fitting is explicit and model inputs are separate."""
from pathlib import Path
import argparse,subprocess,sys,json,datetime
ROOT=Path(__file__).resolve().parents[1]
STEPS={1:'01_data_check.py',2:'02_eda.py',3:'03_cleaning.py',4:'04_features_targets.py',
       5:'05_model_inputs.py',6:'06_train_evaluate.py',7:'07_feedback.py',8:'08_m2_presentation.py'}
MODELS=['LogisticRegression','RandomForest','ExtraTrees','HistGradientBoosting','NeuralProphet']

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',nargs='+',type=int,choices=list(STEPS),default=list(STEPS))
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--fit','--fit-baselines',dest='fit',action='store_true',help='Actually fit/evaluate step06; otherwise export its plan only.')
    p.add_argument('--models',nargs='+',choices=MODELS,default=['LogisticRegression','ExtraTrees','NeuralProphet'])
    p.add_argument('--skip-neuralprophet',action='store_true')
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--np-python',default=str(ROOT/'.venv-neuralprophet/Scripts/python.exe'))
    p.add_argument('--rerun-feedback',action='store_true',help='Actually rerun the separate source/LLM audit at step07.')
    p.add_argument('--llm-python',default=r'C:\Users\USER\anaconda3\envs\torch_gpu\python.exe')
    args=p.parse_args()
    if args.epochs<=0:p.error('--epochs must be positive')
    models=[m for m in args.models if not(args.skip_neuralprophet and m=='NeuralProphet')]
    if args.fit and not models:p.error('At least one model must remain after --skip-neuralprophet')
    steps=sorted(set(args.steps));records=[]
    for step in steps:
        cmd=[sys.executable,str(ROOT/'scripts/m2_steps'/STEPS[step])]
        if step==6:
            cmd+=['--models',*models,'--epochs',str(args.epochs),'--np-python',args.np_python]
            if args.fit:cmd+=['--fit']
        if step==7 and args.rerun_feedback:cmd+=['--rerun-audit','--llm-python',args.llm_python]
        print('STEP',step,subprocess.list2cmdline(cmd),flush=True)
        if args.dry_run:continue
        start=datetime.datetime.now(datetime.timezone.utc).isoformat()
        subprocess.run(cmd,cwd=ROOT,check=True)
        records.append(dict(step=step,file=STEPS[step],started_utc=start,finished_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=cmd))
    if not args.dry_run:
        out=ROOT/'model_results/m2_workflow';out.mkdir(parents=True,exist_ok=True)
        (out/'workflow_run.json').write_text(json.dumps(dict(steps=steps,fit=args.fit,models=models,
            neuralprophet_epochs=args.epochs,rerun_feedback=args.rerun_feedback,executions=records),indent=2),encoding='utf-8')

if __name__=='__main__':main()
