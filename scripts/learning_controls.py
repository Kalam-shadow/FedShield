"""Compatibility command for experiments.learning_controls."""

if __package__:
    from .experiments.learning_controls import ARMS, RATE, chunks, main, run_arm
else:
    from experiments.learning_controls import ARMS, RATE, chunks, main, run_arm

__all__ = ['ARMS', 'RATE', 'chunks', 'main', 'run_arm']

if __name__ == "__main__":
    main()
