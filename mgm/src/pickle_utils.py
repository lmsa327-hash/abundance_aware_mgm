import pickle
import importlib

from mgm.src.MicroCorpus import MicroTokenizer


def _find_trie_class():
    """Try to locate Trie in various places it may live across transformers versions."""
    candidates = [
        ("transformers.tokenization_python", "Trie"),      # transformers 5.x location
        ("transformers.tokenization_utils", "Trie"),        # pre-5.x location
        ("transformers.tokenization_utils_base", "Trie"),
        ("transformers.utils.generic", "Trie"),
    ]
    for module_name, attr in candidates:
        try:
            mod = importlib.import_module(module_name)
            if hasattr(mod, attr):
                return getattr(mod, attr)
        except ImportError:
            continue
    return None


class _FallbackTrie:
    """Minimal reimplementation, used only if the real class can't be found."""
    def __init__(self, *args, **kwargs):
        self.data = {}

    def add(self, word):
        if not word:
            return
        ref = self.data
        for char in word:
            ref[char] = ref.setdefault(char, {})
            ref = ref[char]
        ref[""] = 1

    def __setstate__(self, state):
        self.__dict__.update(state)

    def __repr__(self):
        return f"<FallbackTrie with {len(self.data)} top-level keys>"


class CompatUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "transformers.tokenization_utils" and name == "Trie":
            trie_cls = _find_trie_class()
            if trie_cls is not None:
                return trie_cls
            print("Warning: real Trie class not found, using fallback shim.")
            return _FallbackTrie
        print(module, name)
        if name == 'MicroTokenizer':
            return MicroTokenizer
        return super().find_class(module, name)


def load_corpus(path):
    with open(path, "rb") as f:
        return CompatUnpickler(f).load()


def load(path):
    """Drop-in replacement for pickle.load(open(path, 'rb'))"""
    if hasattr(path, "read"):
        # Already an open file-like object
        return CompatUnpickler(path).load()
    else:
        # It's a path string/PathLike
        with open(path, "rb") as f:
            return CompatUnpickler(f).load()

def loads(data):
    """Drop-in replacement for pickle.loads(data)"""
    import io
    return CompatUnpickler(io.BytesIO(data)).load()


# Usage:
# corpus = load_corpus(args.input)