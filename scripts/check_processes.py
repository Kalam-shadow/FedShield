"""Compatibility command for checks.check_processes."""

if __package__:
    from .checks.check_processes import main
else:
    from checks.check_processes import main

__all__ = ['main']

if __name__ == "__main__":
    main()
