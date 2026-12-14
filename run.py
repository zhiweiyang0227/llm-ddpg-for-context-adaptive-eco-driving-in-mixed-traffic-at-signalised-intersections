"""Train a DDPG controller or run its selected test or generalisation setting."""
import argparse
import json
import os
from pathlib import Path
from shutil import copytree
import subprocess
import sys
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent

def settings(mode):
    path = ROOT/'configs'/(mode+'.json')
    return json.loads(path.read_text())

def link(source, target):
    if not source.is_file():
        raise FileNotFoundError(source)
    target.parent.mkdir(parents=True,exist_ok=True)
    target.symlink_to(source)

def require_checkpoint(prefix):
    for suffix in ('.index','.data-00000-of-00001','.meta'):
        if not Path(str(prefix)+suffix).is_file():
            raise FileNotFoundError(str(prefix)+suffix)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('train','test','generalisation'))
    parser.add_argument('--method',choices=('llm',),default='llm')
    parser.add_argument('--assets',type=Path,default=ROOT,help='Directory containing data/ (defaults to the repository)')
    parser.add_argument('--out',type=Path,required=True,help='A new run directory')
    parser.add_argument('--checkpoint',type=Path,help='TensorFlow checkpoint prefix for evaluation')
    parser.add_argument('--device',default='-1',help='CUDA device index, or -1 for CPU')
    parser.add_argument('--llm-api',default='http://127.0.0.1:7008/v1')
    parser.add_argument('--llm-model',default='qwen-local-ft')
    parser.add_argument('--prepare-only',action='store_true',help='Check files and arrange the run without launching')
    args = parser.parse_args()
    train = args.mode=='train'
    if train and args.checkpoint is not None:
        parser.error('--checkpoint is only available for test and generalisation')
    assets = args.assets.resolve()
    output = args.out.resolve()
    if output.exists():
        raise FileExistsError(output)
    cfg = settings(args.mode)
    env = os.environ.copy()
    env.update(cfg if train else cfg['environment'])
    env.update(CUDA_VISIBLE_DEVICES=args.device, RL_CUDA_VISIBLE_DEVICES=args.device,
               TEST_CUDA_VISIBLE_DEVICES=args.device, PYTHONHASHSEED='3',
               TF_ENABLE_ONEDNN_OPTS='0', PYTHONUNBUFFERED='1', TF_FORCE_GPU_ALLOW_GROWTH='true')
    if train:
        env['RL_SAVE_DIR'] = str(output/'training')
    else:
        ckpt = ROOT/cfg['checkpoint']
        if args.checkpoint is not None:
            ckpt = args.checkpoint.resolve()
        require_checkpoint(ckpt)
        env.update(TEST_RL_CHECKPOINT=str(ckpt),TEST_OUTPUT_DIR=str(output/'replay'),
                   TF_DETERMINISTIC_OPS='1')
    env.update(LOCAL_LLM_API_BASE=args.llm_api,LOCAL_LLM_MODEL=args.llm_model)
    if not args.prepare_only:
        with urlopen(args.llm_api.rstrip('/')+'/models',timeout=5) as response:
            available = json.load(response)['data']
        if args.llm_model not in {model['id'] for model in available}:
            raise ValueError(f'The service must provide {args.llm_model}')
    runtime = output/'run'
    package_dir = runtime/'llm'
    copytree(ROOT/'llm',package_dir)
    evaluation_inputs = {'mat': 'testSet.mat', 'cent1': 'Cent1/CF_pairs.mat'}
    dataset = 'trainSet.mat' if train else evaluation_inputs[env.get('TEST_DATA_SOURCE', 'mat').lower()]
    dataset_path = assets/'data'/dataset
    if assets != ROOT and not dataset_path.is_file():
        dataset_path = assets/'data'/'replay'/dataset
    link(dataset_path,package_dir/dataset)
    if args.prepare_only:
        print(runtime)
        return
    module = 'llm.train' if train else 'llm.test'
    subprocess.run([sys.executable,'-m',module],cwd=runtime,env=env,check=True)
    if not train:
        from scipy.io import loadmat
        simulations=loadmat(output/'replay/RL_sim_3.mat')['RL_sim']
        if len(simulations)!=cfg['episodes']:
            raise ValueError(f'Expected {cfg["episodes"]} evaluated episodes; got {len(simulations)}')
        print(f'{len(simulations)} episode replays saved to {output/"replay"}')

if __name__ == '__main__':
    main()
