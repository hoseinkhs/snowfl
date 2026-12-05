import argparse
import json
import os
import shlex
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def main():
    parser = argparse.ArgumentParser(description='Launch the reported runs listed in cluster/reported_runs.json.')
    parser.add_argument('--list', action='store_true', help='list the runs and exit')
    parser.add_argument('--run', help='run name, for example snowfl_T20_g0.5')
    parser.add_argument('--setting', help='setting, for example cifar10_a0.1')
    parser.add_argument('--seed', type=int, action='append', help='seed, repeat for several (default: all)')
    parser.add_argument('--local', action='store_true', help='run with bash on this machine instead of sbatch')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE', help='override a setting, for example SNOWFL_NUM_ROUNDS=2')
    parser.add_argument('--dry-run', action='store_true', help='print the commands without running them')
    parser.add_argument('sbatch_args', nargs=argparse.REMAINDER, help='arguments for sbatch, after --')
    args = parser.parse_args()
    spec = json.load(open(os.path.join(HERE, 'reported_runs.json')))
    if args.list:
        for entry in spec['runs']:
            print(f"{entry['run']:30s} {entry['setting']:20s} {entry['description']}")
        return 0
    chosen = [e for e in spec['runs'] if (not args.run or e['run'] == args.run) and (not args.setting or e['setting'] == args.setting)]
    if not chosen:
        sys.exit('no run matches, use --list to see the names')
    extra = [a for a in args.sbatch_args if a != '--']
    status = 0
    for entry in chosen:
        for seed in args.seed or spec['seeds']:
            env = {k: v.replace('{seed}', str(seed)) for k, v in entry['env'].items()}
            env.update(item.split('=', 1) for item in args.set)
            output = entry['output'].replace('{seed}', str(seed))
            name = f"{entry['run']}_{entry['setting']}_S{seed}"
            command = ['bash', entry['runner']] if args.local else ['sbatch', '--job-name', name] + extra + [entry['runner']]
            if args.dry_run:
                print(' '.join(f'{k}={shlex.quote(v)}' for k, v in env.items()) + ' ' + ' '.join(shlex.quote(c) for c in command))
                continue
            os.makedirs(os.path.join(ROOT, os.path.dirname(output)), exist_ok=True)
            status |= subprocess.call(command, cwd=ROOT, env={**os.environ, **env})
    return status


if __name__ == '__main__':
    sys.exit(main())
