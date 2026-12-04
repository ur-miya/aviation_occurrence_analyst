import argparse,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from aviation_v1.config import V1Config
from aviation_v1.run import run
if __name__=='__main__':
    p=argparse.ArgumentParser(); d=V1Config()
    p.add_argument('--corpus',type=Path,default=d.corpus_path); p.add_argument('--golden',type=Path,default=d.golden_path); p.add_argument('--output-dir',type=Path,default=d.output_dir); p.add_argument('--limit',type=int); p.add_argument('--narrative-mode',choices=['full','preliminary'],default='full'); p.add_argument('--leakage-only',action='store_true'); a=p.parse_args()
    run(V1Config(corpus_path=a.corpus,golden_path=a.golden,output_dir=a.output_dir),a.limit,a.narrative_mode=='preliminary',a.leakage_only)
