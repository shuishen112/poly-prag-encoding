"""Evaluate frozen PopQA banks with the author's positional generation API.

This integration adapter changes only argument binding. It leaves the frozen
training source, checkpoints, prompt tokens, and official scorer unchanged.
"""

from contextlib import contextmanager
from functools import wraps
import sys


@contextmanager
def positional_generate_compat():
    """Accept the author's single positional input_ids on MTTL's keyword API."""
    from mttl.models.base_model import BaseExpertModel

    original = BaseExpertModel.generate

    @wraps(original)
    def generate(self, *args, **kwargs):
        if len(args) > 1:
            raise TypeError("Expected at most one positional input_ids argument")
        if args:
            if "input_ids" in kwargs:
                raise TypeError("input_ids was provided both positionally and by keyword")
            kwargs["input_ids"] = args[0]
        return original(self, **kwargs)

    BaseExpertModel.generate = generate
    try:
        yield
    finally:
        BaseExpertModel.generate = original


def main(argv=None):
    from . import popqa_study

    argv = list(sys.argv[1:] if argv is None else argv)
    if "--phase" in argv or any(value.startswith("--phase=") for value in argv):
        raise ValueError("This entrypoint fixes --phase evaluate; omit --phase")
    with positional_generate_compat():
        popqa_study.main([*argv, "--phase", "evaluate"])


if __name__ == "__main__":
    main()
