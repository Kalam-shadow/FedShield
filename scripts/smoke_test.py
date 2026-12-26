"""Compatibility command for checks.smoke_test."""

if __package__:
    from .checks.smoke_test import main
else:
    from checks.smoke_test import main

__all__ = ['main']

if __name__ == "__main__":
    main()
