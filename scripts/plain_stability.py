"""Compatibility command for experiments.plain_stability."""

if __package__:
    from .experiments.plain_stability import main
else:
    from experiments.plain_stability import main

__all__ = ['main']

if __name__ == "__main__":
    main()
