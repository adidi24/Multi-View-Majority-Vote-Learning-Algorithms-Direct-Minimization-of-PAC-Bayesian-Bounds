"""Run matched multiview optimizer, disagreement-penalty and KL/Renyi comparisons."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from experiments.run_experiments import CONFIGS, make_dataset, prepare, run_one
from mvpb.util import BINARY_ONLY_BOUNDS


C_TND_METHODS = ('barrier', 'barrier_growing')   # Cooper nuPI dropped from the campaign (author's decision)


def variants(binary, families, orders, ctnd_methods=C_TND_METHODS):
    result = []
    for name in families:
        if name in BINARY_ONLY_BOUNDS and not binary:
            continue
        methods = tuple(ctnd_methods) if name == 'C_TND' else ('barrier',)
        relations = (True,False) if name.startswith('TND_DIS') and not binary else (True,)
        result.extend(itertools.product([name],orders,methods,relations))
    if not result:
        raise ValueError("no applicable bounds for this task")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--dataset',required=True)
    ap.add_argument('--task',required=True)
    ap.add_argument('--config',choices=CONFIGS,default='weak_learner')
    ap.add_argument('--voters',type=int,default=100)
    ap.add_argument('--iterations',type=int,default=1000)
    ap.add_argument('--seeds',nargs='+',type=int,default=list(range(10)))
    ap.add_argument('--fraction',type=float,default=.1)
    ap.add_argument('--alphas',nargs='+',type=float,default=[1.,1.1])
    ap.add_argument('--bounds',nargs='+',default=['C_TND','TND_DIS','TND_DIS_inv'])
    ap.add_argument('--out',type=Path,default=ROOT/'results-paper-pairs')
    ap.add_argument('--ctnd-methods',nargs='+',default=list(C_TND_METHODS),
                    choices=['barrier','barrier_growing','cooper_nupi'])
    args=ap.parse_args()
    if args.voters<1 or args.iterations<1 or not 0 < args.fraction <= 1:
        ap.error('require positive voters, iterations and a labeled fraction in (0,1]')
    dataset=make_dataset(args.dataset)
    np.random.seed(0)
    xs,y,test_size,groups=prepare(dataset,args.task,'paper',return_groups=True)
    trials=variants(len(np.unique(y))<=2,args.bounds,args.alphas,args.ctnd_methods)
    cfg=dict(CONFIGS[args.config],n_estimators=args.voters)
    target=(args.out/args.dataset/args.task.replace(':','-')/args.config/
            ('ctnd-'+'-'.join(args.ctnd_methods) if 'C_TND' in args.bounds else '.')/
            f"v{args.voters}_i{args.iterations}_s{args.fraction}"/
            ('-'.join(args.bounds)+'_a'+'-'.join(map(str,args.alphas))))
    target.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        file=target/f'seed-{seed}.csv'
        if file.exists():
            previous=pd.read_csv(file)
            if len(previous)!=len(trials) or previous.Split_SHA256.nunique()!=1:
                raise ValueError(f'incomplete results in {file}')
            print('already complete',file,flush=True)
            continue
        rows=run_one(xs,y,test_size,seed,args.fraction,1.,cfg,[],True,args.iterations,
                     getattr(dataset,'select_chi2',None),seed,lambda msg: print(msg,flush=True),
                     version='paper',missing_rate=getattr(dataset,'rate_missing_values',None),trials=trials,
                     groups=groups)
        for row in rows:
            row.update(Dataset=args.dataset,Task=args.task,Config=args.config,Labeled_fraction=args.fraction)
        tmp=file.with_suffix(f'.{os.getpid()}.tmp')
        pd.DataFrame(rows).to_csv(tmp,index=False)
        tmp.replace(file)
        print('saved',file,flush=True)


if __name__=='__main__':
    main()
