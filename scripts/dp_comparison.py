"""Compatibility command for experiments.dp_comparison."""

if __package__:
    from .experiments.dp_comparison import main
else:
    from experiments.dp_comparison import main

__all__ = ['main']

if __name__ == "__main__":
    main()
