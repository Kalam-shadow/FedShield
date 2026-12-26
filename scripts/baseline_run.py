"""Compatibility command for fedshield.entrypoints.baseline."""

from fedshield.entrypoints.baseline import git_commit, main

__all__ = ['git_commit', 'main']

if __name__ == "__main__":
    main()
