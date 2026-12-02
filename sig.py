import ast
import pathlib

for path in sorted(pathlib.Path("src/runready").rglob("*.py")):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    print(f"## {path.as_posix()}")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
            print(f"  def {node.name}({ast.unparse(node.args)}){ret}")
        elif isinstance(node, ast.ClassDef):
            print(f"  class {node.name}")
            for m in node.body:
                if isinstance(m, ast.FunctionDef):
                    print(f"      def {m.name}({ast.unparse(m.args)})")
                elif isinstance(m, ast.AnnAssign):
                    print(f"      {ast.unparse(m)}")