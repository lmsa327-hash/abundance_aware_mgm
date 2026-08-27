"""patch_transformers.py - Import this once at the start of execution."""
import sys
import transformers.tokenization_utils


class Trie:
    def __init__(self):
        self.data = {}
        self._tokens = set()

    def add(self, sequence: str):
        if not sequence:
            return
        self._tokens.add(sequence)
        ref = self.data
        for char in sequence:
            ref = ref.setdefault(char, {})
        ref[""] = 1

transformers.tokenization_utils.Trie = Trie
sys.modules["transformers.tokenization_utils"].Trie = Trie

print("LOADED")