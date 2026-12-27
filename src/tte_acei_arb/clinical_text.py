import re

SURROGATE_PATTERN = re.compile(r"[\ud800-\udfff]")
