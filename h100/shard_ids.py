#!/usr/bin/env python3
"""Print the i-th shard (stride g) of a comma-separated card list.

Slicing in a helper instead of inline shell keeps the heredoc/argument quoting out of the run script,
which is where nested quotes kept breaking it.
"""
import os
import sys

ids = [x for x in os.environ["IDS"].strip().split(",") if x]
i, g = int(sys.argv[1]), int(sys.argv[2])
print(",".join(ids[i::g]))
