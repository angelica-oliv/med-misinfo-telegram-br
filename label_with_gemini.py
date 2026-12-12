#!/usr/bin/env python3
"""Alias compatível para `label_with_llm.py --provider gemini`."""

from label_with_llm import main

if __name__ == "__main__":
    main(default_provider="gemini")
