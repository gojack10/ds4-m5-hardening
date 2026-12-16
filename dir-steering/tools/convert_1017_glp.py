#!/usr/bin/env -S uv run --with gguf python
"""Keep the original converter entry point in regular-file-only campaign snapshots."""
from convert_glp import convert, main

if __name__ == '__main__':
    main()
