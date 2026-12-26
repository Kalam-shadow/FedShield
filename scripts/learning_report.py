"""Compatibility command for experiments.learning_report."""

if __package__:
    from .experiments.learning_report import main
else:
    from experiments.learning_report import main

__all__ = ['main']

if __name__ == "__main__":
    main()
