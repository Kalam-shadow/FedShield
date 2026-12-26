"""Compatibility command for experiments.model_pilot."""

if __package__:
    from .experiments.model_pilot import main
else:
    from experiments.model_pilot import main

__all__ = ['main']

if __name__ == "__main__":
    main()
