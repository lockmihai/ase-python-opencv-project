#!/usr/bin/env python3
"""Small wrapper to run the package module as a CLI."""
import subprocess
import sys

if __name__ == "__main__":
    args = ['python3', '-m', 'opencv_project.process_image'] + sys.argv[1:]
    sys.exit(subprocess.call(args))
