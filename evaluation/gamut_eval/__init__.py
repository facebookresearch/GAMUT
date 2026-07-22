# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

"""GAMUT public evaluation harness.

Rubric-graded scoring of model answers against per-example rubrics, using an
OpenAI-compatible chat-completions endpoint as the judge. Zero proprietary
dependencies — everything here runs on public PyPI packages.
"""

__version__ = "0.1.0"
