import argparse
import random
import numpy as np


def main():
    parser = argparse.ArgumentParser(description='Computational Physics interim project')
    group = parser.add_mutually_exclusive_group(required=True)
    for number in (2, 3, 4):
        group.add_argument(f'--task{number}', dest='task',
                           action='store_const', const=number)
    args = parser.parse_args()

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
    run(S0)


if __name__ == '__main__':
    main()
