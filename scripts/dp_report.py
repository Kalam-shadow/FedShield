"""Compatibility command for experiments.dp_report."""

if __package__:
    from .experiments.dp_report import main
else:
    from experiments.dp_report import main

__all__ = ['main']

if __name__ == "__main__":
    main()
