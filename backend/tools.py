import ast
from typing import Any, Dict, Optional


ALLOWED_AST_NODES = {
    ast.Expression,
    ast.Call,
    ast.Attribute,
    ast.Name,
    ast.Load,
    ast.Constant,
    ast.Tuple,
    ast.List,
    ast.Dict,
    ast.Set,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.Mod,
    ast.Compare,
    ast.Eq,
    ast.NotEq,
    ast.Gt,
    ast.GtE,
    ast.Lt,
    ast.LtE,
    ast.IfExp,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Subscript,
    ast.Slice,
    ast.Assign,
    ast.AugAssign,
    ast.FunctionDef,
    ast.Return,
    ast.For,
    ast.While,
    ast.If,
    ast.Pass,
    ast.keyword,
}


def safe_execute_python(code: str, env: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Execute a limited Python expression in a controlled environment."""
    if env is None:
        env = {}

    tree = ast.parse(code, mode="exec")
    for node in ast.walk(tree):
        if not isinstance(node, tuple(ALLOWED_AST_NODES)):
            raise ValueError(f"Unsupported code element: {type(node).__name__}")

    exec(code, {"__builtins__": {"sum": sum, "len": len, "min": min, "max": max, "round": round}}, env)
    return {"status": "success", "result": env}


def safe_execute_sql(query: str, connection: Any) -> Dict[str, Any]:
    """Run SQL safely using a DB-API connection."""
    cursor = connection.cursor()
    try:
        cursor.execute(query)
        rows = cursor.fetchall()
        return {"status": "success", "rows": rows, "row_count": len(rows)}
    except Exception as exc:
        return {"status": "error", "message": str(exc)}
    finally:
        cursor.close()
