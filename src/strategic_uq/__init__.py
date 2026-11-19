"""Strategic-decision experiments for LLM uncertainty quantification.

Each game samples randomized instances at a configurable difficulty, poses them to
LLMs (Together AI), and scores every answer by exact regret against the best response
to a fully specified opponent. See README.md in this folder for usage.
"""
