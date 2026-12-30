"""Source and expected ranges copied from tests/test_code_outline.py at 50e98d1."""

from .runtime_fixtures import MODEL_REL

MODEL = '''\
import math


class M6Model(Base):
    dropout = 0.1

    def __init__(self):
        self.a = 1

    async def forward(self, x):
        def inner():
            return x
        return inner()


@decorated
def build(config):
    return M6Model()
'''

OTHER = MODEL_REL.rsplit("/", 1)[0] + "/late.py"
FILES = {MODEL_REL: MODEL, OTHER: "x = 1\n\f\nclass Late:\n    pass\n"}
SYMBOLS = {
    (MODEL_REL, "class M6Model"): (4, 13),
    (MODEL_REL, "M6Model.__init__"): (7, 8),
    (MODEL_REL, "M6Model.forward"): (10, 13),
    (MODEL_REL, "def build"): (17, 18),
    # Both the form feed and its following newline are line separators for read_code.
    (OTHER, "class Late"): (4, 5),
}
