"""Compatibility command for experiments.dp_pilot."""

if __package__:
    from .experiments.dp_pilot import main
else:
    from experiments.dp_pilot import main

__all__ = ['main']

if __name__ == "__main__":
    main()
