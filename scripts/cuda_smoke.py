"""Compatibility command for checks.cuda_smoke."""

if __package__:
    from .checks.cuda_smoke import main
else:
    from checks.cuda_smoke import main

__all__ = ['main']

if __name__ == "__main__":
    main()
