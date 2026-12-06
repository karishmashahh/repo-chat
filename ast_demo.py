import ast

from chunk_code import get_lines

source = '''
import os

@decorator
def add(a, b):
    """Add two numbers."""
    return a + b

class Dog:
    def bark(self):
        return "woof"
'''

tree = ast.parse(source)
if __name__ == "__main__":
    for node in tree.body:
        print(type(node).__name__, getattr(node, "name", None), node.lineno, node.end_lineno)

# print(get_lines(source, 8, 11))