from .classification import Classifier
from .language_models import LM
from .seq2seq import Translator


def build(c):
    return dict(
        translation=Translator,
        language_modeling=LM,
        memory=Classifier,
        classification=Classifier,
    )[c["task"]](c)
