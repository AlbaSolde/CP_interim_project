import argparse
import random
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path
from itertools import count


def main():
    parser = argparse.ArgumentParser(description='Computational Physics interim project')
    group = parser.add_mutually_exclusive_group(required=True)
    for number in (2, 3, 4, 5):
        group.add_argument(f'-task{number}', f'--task{number}', dest='task',
                           action='store_const', const=number)
    parser.add_argument('--save', action='store_true', help='Save figures instead of showing them')
    args = parser.parse_args()

    
    if args.save:
        matplotlib.use('Agg')
    if args.save:
        folder = Path(f'figures/task{args.task}')
        folder.mkdir(parents=True, exist_ok=True)
        indices = count(1)
        def save_figures():
            for number in plt.get_fignums():
                fig = plt.figure(number)
                fig.savefig(folder / f'figure_{next(indices):02d}.png', dpi=200, bbox_inches='tight')
                plt.close(fig)
        plt.show = save_figures

    rng = random.Random(7)
    # INIT STATE: (x0, v0, w10, w20)
    S0 = np.array([0.1, 0., rng.uniform(-0.099, 0.099), rng.uniform(-0.099, 0.099)])
    print('Initial state S =', S0)

    if args.task == 2:
        from task2 import run
    elif args.task == 3:
        from task3 import run
    elif args.task == 4:
        from task4 import run
    else:
        from test import run
    run(S0)


if __name__ == '__main__':
    main()
