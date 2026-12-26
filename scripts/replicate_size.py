"""Compatibility command for experiments.replicate_size."""

if __package__:
    from .experiments.replicate_size import main
else:
    from experiments.replicate_size import main

__all__ = ['main']

if __name__ == "__main__":
    main()
