"""Run Rider benchmarks from the source tree."""
import os


if __name__ == '__main__':
    os.environ.setdefault('TORCHDYNAMO_DISABLE', '1')
    os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
    os.environ.setdefault('OMP_NUM_THREADS', '1')

    from rider.cli import main

    main()
